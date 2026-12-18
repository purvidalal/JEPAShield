#!/usr/bin/env bash
# Run on your LAPTOP (needs the gcloud CLI, logged in). Creates one L4 spot VM and copies this project to it.
#
# Columbia's organization policy forbids public IPs on VMs (constraints/compute.vmExternalIpAccess), so:
#   - the VM gets NO public IP (--no-address)
#   - you SSH / copy files through Google's IAP tunnel (--tunnel-through-iap)
#   - the VM reaches the internet (pip install) through Cloud NAT: outbound only, a few cents
#   - the VM reaches the bucket through Private Google Access
# All network steps are idempotent: safe to rerun this script.
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/config.sh
REGION="${ZONE%-*}"

gcloud config set project "$PROJECT_ID"
gcloud services enable compute.googleapis.com storage.googleapis.com iap.googleapis.com

if gcloud storage ls "$BUCKET" >/dev/null 2>&1; then
  echo "Using existing bucket $BUCKET"
else
  echo "WARNING: cannot read $BUCKET with your login. Check the name / access in gcp/config.sh (continuing with the VM)."
fi

# ---- private networking (no public IP) ----
echo "Network: Private Google Access on default/$REGION"
gcloud compute networks subnets update default --region="$REGION" --enable-private-ip-google-access
if ! gcloud compute firewall-rules describe jshield-allow-iap-ssh >/dev/null 2>&1; then
  echo "Network: firewall rule for IAP SSH"
  gcloud compute firewall-rules create jshield-allow-iap-ssh --network=default --direction=INGRESS \
    --action=allow --rules=tcp:22 --source-ranges=35.235.240.0/20
fi
if ! gcloud compute routers describe jshield-router --region="$REGION" >/dev/null 2>&1; then
  echo "Network: Cloud Router + NAT (outbound internet for pip)"
  gcloud compute routers create jshield-router --network=default --region="$REGION"
fi
if ! gcloud compute routers nats describe jshield-nat --router=jshield-router --region="$REGION" >/dev/null 2>&1; then
  gcloud compute routers nats create jshield-nat --router=jshield-router --region="$REGION" \
    --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
fi

if [[ -z "$IMAGE_FAMILY" ]]; then
  IMAGE_FAMILY=$(gcloud compute images list --project=deeplearning-platform-release --no-standard-images \
      --filter="family~'^(pytorch|common)-.*cu12' AND NOT family~'(arm64|xla|tpu|tf)'" \
      --sort-by=~creationTimestamp --limit=1 --format="value(family)")
fi
[[ -n "$IMAGE_FAMILY" ]] || { echo "Could not auto-pick an image. Run:
  gcloud compute images list --project=deeplearning-platform-release --no-standard-images | grep -i cu12
and set IMAGE_FAMILY in gcp/config.sh"; exit 1; }
echo "Using image family: $IMAGE_FAMILY"

PROV=(); [[ "$SPOT" == "1" ]] && PROV=(--provisioning-model=SPOT --instance-termination-action=STOP)

if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" >/dev/null 2>&1; then
  echo "VM $VM_NAME already exists, skipping creation"
else
  # g2-standard-4 comes with exactly one NVIDIA L4 attached; no --accelerator flag needed.
  gcloud compute instances create "$VM_NAME" \
    --zone="$ZONE" --machine-type=g2-standard-4 \
    "${PROV[@]}" --maintenance-policy=TERMINATE \
    --no-address \
    --image-family="$IMAGE_FAMILY" --image-project=deeplearning-platform-release \
    --boot-disk-size=100GB --boot-disk-type=pd-balanced \
    --scopes=cloud-platform \
    --metadata=install-nvidia-driver=True \
    --metadata-from-file=startup-script=gcp/startup.sh
fi

echo "Waiting for SSH through IAP (first boot takes 1-3 min)..."
ok=0
for i in $(seq 1 30); do
  # --quiet: no interactive passphrase prompt, which would otherwise hang invisibly
  gcloud compute ssh "$VM_NAME" --zone="$ZONE" --tunnel-through-iap --quiet --command="true" >/dev/null 2>&1 && { ok=1; break; }
  sleep 10
done
[[ $ok == 1 ]] || { echo "SSH not ready after 5 min. Try:  gcloud compute ssh $VM_NAME --zone=$ZONE --tunnel-through-iap
(it shows the real error), then rerun gcp/push_code.sh"; exit 1; }
bash gcp/push_code.sh
echo
echo "Done. Next:  gcloud compute ssh $VM_NAME --zone=$ZONE --tunnel-through-iap"
