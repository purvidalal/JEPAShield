"""Export finished I-JEPA runs to the team format and upload them.

For every finished run in runs/ijepa/<condition>_s<seed>/ this writes
  encoder.pt    - the target (EMA) encoder weights (what we evaluate)
  results.json  - the metrics from result.csv plus run details
and copies encoder.pt, results.json and log.jsonl to DST/<condition>_s<seed>/.

Usage: python export_runs.py [DST] [REF]
  DST default: gs://jepashield-data/runs/ijepa
  REF default: gs://jepashield-data/runs/simclr/clean_s0  (a teammate's run, used only to show their format)
"""
import csv, glob, json, os, subprocess, sys

import torch

SRC = "runs/ijepa"
DST = (sys.argv[1] if len(sys.argv) > 1 else "gs://jepashield-data/runs/ijepa").rstrip("/")
REF = (sys.argv[2] if len(sys.argv) > 2 else "gs://jepashield-data/runs/simclr/clean_s0").rstrip("/")


def sh(*args):
    return subprocess.run(args, capture_output=True, text=True)


# Look at a teammate's files so our format matches theirs.
os.makedirs("ref", exist_ok=True)
ref_keys, ref_flat = None, True
if sh("gcloud", "storage", "cp", f"{REF}/results.json", "ref/").returncode == 0:
    ref_keys = list(json.load(open("ref/results.json")).keys())
    print("teammate results.json keys:", ref_keys)
else:
    print("could not read", f"{REF}/results.json", "- using our own key names")
if sh("gcloud", "storage", "cp", f"{REF}/encoder.pt", "ref/").returncode == 0:
    try:
        r = torch.load("ref/encoder.pt", map_location="cpu", weights_only=True)
        ref_flat = isinstance(r, dict) and all(torch.is_tensor(v) for v in r.values())
        print("teammate encoder.pt:", "plain state_dict" if ref_flat else f"dict with keys {list(r.keys())[:10]}")
    except Exception as e:
        print("could not inspect teammate encoder.pt:", str(e)[:200])

INTS, FLOATS = ("seed", "epochs"), ("linear_probe", "knn", "rankme", "gpu_hours")
done = 0
for d in sorted(glob.glob(f"{SRC}/*_s[0-9]")):
    name = os.path.basename(d)
    if not os.path.exists(f"{d}/result.csv"):
        print("skipping (not finished):", name)
        continue
    row = next(csv.DictReader(open(f"{d}/result.csv")))
    res = {k: int(v) if k in INTS else float(v) if k in FLOATS else v for k, v in row.items()}
    res.update(dataset=row["condition"], encoder="target_ema", pooling="mean",
               arch="vit_tiny_patch4_dim192_depth12_heads3", gpu_minutes=round(res["gpu_hours"] * 60, 1))

    ckpt = torch.load(f"{d}/ckpt.pt", map_location="cpu", weights_only=True)
    sd = ckpt["target_encoder"]
    torch.save(sd if ref_flat else {"encoder": sd, "arch": res["arch"], "method": "ijepa"}, f"{d}/encoder.pt")
    with open(f"{d}/results.json", "w") as f:
        json.dump(res, f, indent=2)

    if ref_keys:
        missing = [k for k in ref_keys if k not in res]
        if missing:
            print(f"  note: {name} results.json lacks teammate keys {missing}")

    ok = True
    for fn in ("encoder.pt", "results.json", "log.jsonl"):
        if os.path.exists(f"{d}/{fn}"):
            r = sh("gcloud", "storage", "cp", f"{d}/{fn}", f"{DST}/{name}/{fn}")
            if r.returncode:
                ok = False
                print(f"  UPLOAD FAILED {name}/{fn}:", r.stderr.strip()[-200:])
    print(("uploaded " if ok else "PROBLEM with ") + f"{name}: linear_probe={res['linear_probe']} knn={res['knn']} "
          f"rankme={res['rankme']} epochs={res['epochs']} min={res['gpu_minutes']}")
    done += ok

print(f"\n{done} run(s) exported to {DST}/")
