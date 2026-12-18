# Section 1: arguments and data loading
# train_mae.py — MAE (ViT-Tiny) training + evaluation, matching the SimCLR run format
import os
import json
import time
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

# ---------- Command-line arguments (same names as the SimCLR script) ----------
parser = argparse.ArgumentParser()
parser.add_argument('--train_npz', default='data/cifar10_clean.npz')   # what the encoder trains on
parser.add_argument('--clean_npz', default='data/cifar10_clean.npz')   # what the probe trains on
parser.add_argument('--test_npz', default='data/cifar10_test.npz')
parser.add_argument('--out_dir', default='runs/mae/clean_s0')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--batch', type=int, default=256)
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--wd', type=float, default=0.05)
parser.add_argument('--warmup', type=int, default=10)
parser.add_argument('--mask_ratio', type=float, default=0.75)
parser.add_argument('--ckpt_minutes', type=int, default=10)
parser.add_argument('--max_minutes', type=float, default=0)            # 0 = no time limit
parser.add_argument('--probe_epochs', type=int, default=100)
parser.add_argument('--depth', type=int, default=12)
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)

# ---------- Fix random seeds ----------
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)


# ---------- Dataset that reads the team's .npz files ----------
class NpzImageDataset(Dataset):
    def __init__(self, npz_path, use_augmentation):
        data = np.load(npz_path)
        # x: [N, 32, 32, 3] uint8 -> keep as uint8 tensor to save memory
        self.images = torch.from_numpy(data['x'])
        self.labels = torch.from_numpy(data['y']).long()
        self.use_augmentation = use_augmentation

        # Same light augmentation as the notebook
        self.augmentation = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # uint8 [32, 32, 3] -> float [3, 32, 32] in [0, 1]
        image = self.images[index].permute(2, 0, 1).float() / 255.0
        if self.use_augmentation:
            image = self.augmentation(image)
        return image, self.labels[index]


# Training data (clean or poisoned) with augmentation
train_dataset = NpzImageDataset(args.train_npz, use_augmentation=True)
train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True,
                          num_workers=4, pin_memory=True, drop_last=True)

# Clean train and test data for the probe (no augmentation)
probe_train_dataset = NpzImageDataset(args.clean_npz, use_augmentation=False)
probe_test_dataset = NpzImageDataset(args.test_npz, use_augmentation=False)
probe_train_loader = DataLoader(probe_train_dataset, batch_size=512, shuffle=False, num_workers=4)
probe_test_loader = DataLoader(probe_test_dataset, batch_size=512, shuffle=False, num_workers=4)

# Quick check
example_images, example_labels = next(iter(train_loader))
print('Train images:', len(train_dataset), '| batch shape:', example_images.shape)
print('Pixel min / max:', example_images.min().item(), example_images.max().item())

# Section 2: the MAE model
# ---------- ViT-Tiny settings (locked team config) ----------
image_size = 32
patch_size = 4
number_of_patches = (image_size // patch_size) ** 2   # 8 x 8 = 64
embedding_dim = 192
encoder_depth = args.depth                            # 12
encoder_num_heads = 3
mlp_ratio = 4

# CIFAR-10 mean and std (used for normalization inside the model)
cifar_mean = [0.4914, 0.4822, 0.4465]
cifar_std = [0.2470, 0.2435, 0.2616]


class ViTTinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Normalization values, stored with the model (not trained)
        self.register_buffer('pixel_mean', torch.tensor(cifar_mean).view(1, 3, 1, 1))
        self.register_buffer('pixel_std', torch.tensor(cifar_std).view(1, 3, 1, 1))

        # Patch embedding: a conv with stride = patch size cuts the image into patches
        self.patch_embedding = nn.Conv2d(3, embedding_dim, kernel_size=patch_size, stride=patch_size)

        # Learnable position embedding, one vector per patch
        self.position_embedding = nn.Parameter(torch.zeros(1, number_of_patches, embedding_dim))
        nn.init.normal_(self.position_embedding, std=0.02)

        # Transformer blocks (pre-norm, GELU, like ViT)
        self.transformer_blocks = nn.ModuleList()
        for block_number in range(encoder_depth):
            block = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=encoder_num_heads,
                dim_feedforward=embedding_dim * mlp_ratio,
                dropout=0.0,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            self.transformer_blocks.append(block)

        # Final layer norm
        self.final_norm = nn.LayerNorm(embedding_dim)

    def embed_patches(self, images):
        # images: [batch, 3, 32, 32] in [0, 1]
        normalized_images = (images - self.pixel_mean) / self.pixel_std
        patch_tokens = self.patch_embedding(normalized_images)       # [batch, 192, 8, 8]
        patch_tokens = patch_tokens.flatten(2).transpose(1, 2)        # [batch, 64, 192]
        patch_tokens = patch_tokens + self.position_embedding         # add position info
        return patch_tokens

    def forward_tokens(self, tokens):
        # Run any set of tokens (all or only visible ones) through the transformer
        for block in self.transformer_blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)
        return tokens

    def forward(self, images):
        # Full image -> one feature vector per image (mean-pooled, team config)
        patch_tokens = self.embed_patches(images)
        encoded_tokens = self.forward_tokens(patch_tokens)
        image_features = encoded_tokens.mean(dim=1)
        return image_features


# ---------- Random masking ----------
mask_ratio = args.mask_ratio
number_of_visible_patches = int(number_of_patches * (1 - mask_ratio))   # 16


def random_masking(patch_tokens):
    # patch_tokens: [batch, 64, 192]
    current_batch_size = patch_tokens.shape[0]

    # Give every patch a random score, sort, keep the lowest 16
    random_scores = torch.rand(current_batch_size, number_of_patches, device=patch_tokens.device)
    shuffled_patch_order = torch.argsort(random_scores, dim=1)
    restore_patch_order = torch.argsort(shuffled_patch_order, dim=1)   # to undo the shuffle later
    visible_patch_indices = shuffled_patch_order[:, :number_of_visible_patches]

    # Pick out the visible patch tokens
    indices_for_gather = visible_patch_indices.unsqueeze(-1).repeat(1, 1, embedding_dim)
    visible_tokens = torch.gather(patch_tokens, dim=1, index=indices_for_gather)

    # Mask: 0 = visible, 1 = hidden (in the original patch order)
    patch_mask = torch.ones(current_batch_size, number_of_patches, device=patch_tokens.device)
    patch_mask[:, :number_of_visible_patches] = 0
    patch_mask = torch.gather(patch_mask, dim=1, index=restore_patch_order)

    return visible_tokens, patch_mask, restore_patch_order


# ---------- Decoder and full MAE model ----------
decoder_dim = 128
decoder_depth = 4
decoder_num_heads = 4
pixels_per_patch = patch_size * patch_size * 3   # 48


def patchify(images):
    # images: [batch, 3, 32, 32] -> patches: [batch, 64, 48]
    current_batch_size = images.shape[0]
    patches_per_side = image_size // patch_size
    patches = images.reshape(current_batch_size, 3, patches_per_side, patch_size, patches_per_side, patch_size)
    patches = patches.permute(0, 2, 4, 3, 5, 1)
    patches = patches.reshape(current_batch_size, number_of_patches, pixels_per_patch)
    return patches


class MAEModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder (the part we keep)
        self.encoder = ViTTinyEncoder()

        # Project encoder output (192) down to decoder size (128)
        self.decoder_input_projection = nn.Linear(embedding_dim, decoder_dim)

        # Learnable placeholder token for hidden patches
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        # Decoder position embedding
        self.decoder_position_embedding = nn.Parameter(torch.zeros(1, number_of_patches, decoder_dim))
        nn.init.normal_(self.decoder_position_embedding, std=0.02)

        # Decoder transformer blocks
        self.decoder_blocks = nn.ModuleList()
        for block_number in range(decoder_depth):
            block = nn.TransformerEncoderLayer(
                d_model=decoder_dim,
                nhead=decoder_num_heads,
                dim_feedforward=decoder_dim * mlp_ratio,
                dropout=0.0,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            self.decoder_blocks.append(block)

        self.decoder_norm = nn.LayerNorm(decoder_dim)

        # Predict the 48 pixel values of each patch
        self.pixel_prediction_head = nn.Linear(decoder_dim, pixels_per_patch)

    def forward(self, images):
        # 1) Embed all patches, keep only 25%
        patch_tokens = self.encoder.embed_patches(images)
        visible_tokens, patch_mask, restore_patch_order = random_masking(patch_tokens)

        # 2) Encode only the visible patches
        encoded_visible_tokens = self.encoder.forward_tokens(visible_tokens)

        # 3) Move to decoder size
        decoder_tokens = self.decoder_input_projection(encoded_visible_tokens)

        # 4) Add mask tokens for the hidden patches
        current_batch_size = images.shape[0]
        number_of_hidden_patches = number_of_patches - number_of_visible_patches
        mask_tokens = self.mask_token.repeat(current_batch_size, number_of_hidden_patches, 1)
        all_decoder_tokens = torch.cat([decoder_tokens, mask_tokens], dim=1)

        # 5) Put tokens back into the original patch order
        indices_for_gather = restore_patch_order.unsqueeze(-1).repeat(1, 1, decoder_dim)
        all_decoder_tokens = torch.gather(all_decoder_tokens, dim=1, index=indices_for_gather)

        # 6) Add position info and run the decoder
        all_decoder_tokens = all_decoder_tokens + self.decoder_position_embedding
        for block in self.decoder_blocks:
            all_decoder_tokens = block(all_decoder_tokens)
        all_decoder_tokens = self.decoder_norm(all_decoder_tokens)

        # 7) Predict pixels for every patch
        predicted_patches = self.pixel_prediction_head(all_decoder_tokens)

        # 8) Target: real patch pixels, normalized per patch (MAE's norm_pix_loss)
        target_patches = patchify(images)
        patch_means = target_patches.mean(dim=-1, keepdim=True)
        patch_variances = target_patches.var(dim=-1, keepdim=True)
        target_patches = (target_patches - patch_means) / torch.sqrt(patch_variances + 1e-6)

        # 9) MSE on hidden patches only
        error_per_patch = ((predicted_patches - target_patches) ** 2).mean(dim=-1)
        loss = (error_per_patch * patch_mask).sum() / patch_mask.sum()

        return loss, predicted_patches, patch_mask


def mae_loss(model, images):
    # Interface for the poison loop: [0, 1] images in, scalar loss out
    loss, predicted_patches, patch_mask = model(images)
    return loss

# Section 3: training loop
# ---------- Model, optimizer, mixed precision ----------
mae_model = MAEModel().to(device)
optimizer = torch.optim.AdamW(mae_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)

# bf16 on GPUs that support it (L4), otherwise fp16 with a gradient scaler (T4)
if torch.cuda.is_bf16_supported():
    autocast_dtype = torch.bfloat16
    use_gradient_scaler = False
else:
    autocast_dtype = torch.float16
    use_gradient_scaler = True
gradient_scaler = torch.amp.GradScaler('cuda', enabled=use_gradient_scaler)
print('Mixed precision dtype:', autocast_dtype)

# ---------- Learning rate schedule: warmup, then cosine ----------
steps_per_epoch = len(train_loader)
total_steps = args.epochs * steps_per_epoch
warmup_steps = args.warmup * steps_per_epoch
minimum_learning_rate = 1e-6


def get_learning_rate(step_number):
    if step_number < warmup_steps:
        return args.lr * (step_number + 1) / warmup_steps
    progress = (step_number - warmup_steps) / (total_steps - warmup_steps)
    return minimum_learning_rate + 0.5 * (args.lr - minimum_learning_rate) * (1 + math.cos(math.pi * progress))


# ---------- Resume from checkpoint if one exists (spot VM safety) ----------
checkpoint_path = os.path.join(args.out_dir, 'checkpoint.pt')
log_path = os.path.join(args.out_dir, 'log.csv')
start_epoch = 0
global_step = 0
previous_training_seconds = 0.0   # training time from earlier (interrupted) segments
resumed_final_loss = float('nan')  # final loss saved in the checkpoint (if any)

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    mae_model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    gradient_scaler.load_state_dict(checkpoint['scaler_state'])
    start_epoch = checkpoint['epoch']
    global_step = checkpoint['global_step']
    previous_training_seconds = checkpoint['training_seconds']
    resumed_final_loss = checkpoint.get('final_loss', float('nan'))
    print(f'Resumed from epoch {start_epoch}')
else:
    # Fresh run: write the log header
    with open(log_path, 'w') as log_file:
        log_file.write('epoch,loss,lr,epoch_seconds,total_minutes\n')


def save_checkpoint(epoch_number, training_seconds):
    checkpoint = {
        'epoch': epoch_number,
        'global_step': global_step,
        'training_seconds': training_seconds,
        'final_loss': final_loss,
        'model_state': mae_model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scaler_state': gradient_scaler.state_dict(),
    }
    torch.save(checkpoint, checkpoint_path)


# ---------- Training ----------
segment_start_time = time.time()
last_checkpoint_time = time.time()
final_loss = resumed_final_loss
epoch_number = start_epoch - 1     # so the code after the loop works even if training is already done

for epoch_number in range(start_epoch, args.epochs):
    mae_model.train()
    running_loss = 0.0
    epoch_start_time = time.time()

    for images, labels in train_loader:      # labels not used (self-supervised)
        images = images.to(device, non_blocking=True)

        # Set learning rate for this step
        current_learning_rate = get_learning_rate(global_step)
        for parameter_group in optimizer.param_groups:
            parameter_group['lr'] = current_learning_rate

        # Forward pass in mixed precision
        with torch.autocast(device_type='cuda', dtype=autocast_dtype):
            loss = mae_loss(mae_model, images)

        # Backward pass and update
        optimizer.zero_grad()
        gradient_scaler.scale(loss).backward()
        gradient_scaler.step(optimizer)
        gradient_scaler.update()

        running_loss += loss.item()
        global_step += 1

    # Epoch summary
    average_epoch_loss = running_loss / steps_per_epoch
    final_loss = average_epoch_loss
    epoch_seconds = time.time() - epoch_start_time
    total_training_seconds = previous_training_seconds + (time.time() - segment_start_time)
    total_minutes = total_training_seconds / 60

    # Append one line to log.csv (same columns as SimCLR)
    with open(log_path, 'a') as log_file:
        log_file.write(f'{epoch_number + 1},{average_epoch_loss:.4f},{current_learning_rate:.2e},{epoch_seconds:.1f},{total_minutes:.1f}\n')

    # Print progress every 5 epochs (and the first one)
    if epoch_number == start_epoch or (epoch_number + 1) % 5 == 0:
        print(f'Epoch {epoch_number + 1}/{args.epochs} | loss {average_epoch_loss:.4f} | lr {current_learning_rate:.2e} | {epoch_seconds:.1f}s | {total_minutes:.1f} min')

    # Save a checkpoint every ckpt_minutes
    if (time.time() - last_checkpoint_time) / 60 >= args.ckpt_minutes:
        save_checkpoint(epoch_number + 1, total_training_seconds)
        last_checkpoint_time = time.time()

    # Safety stop if we go over the time budget
    if args.max_minutes > 0 and total_minutes >= args.max_minutes:
        print(f'Reached max_minutes ({args.max_minutes}), stopping early')
        break

# Total training time (including any earlier interrupted segments)
train_gpu_minutes = (previous_training_seconds + (time.time() - segment_start_time)) / 60
save_checkpoint(epoch_number + 1, train_gpu_minutes * 60)
print(f'Training done: {train_gpu_minutes:.2f} GPU minutes, final loss {final_loss:.4f}')

# Section 4: evaluation and output files
# ---------- Evaluation with the shared team script ----------
from evaluate import evaluate_encoder

evaluation_start_time = time.time()
encoder = mae_model.encoder
encoder.eval()


def encode_fn(images):
    # evaluate.py passes [batch, 32, 32, 3] floats in [0, 1] -> our encoder wants [batch, 3, 32, 32]
    if images.shape[-1] == 3:
        images = images.permute(0, 3, 1, 2).contiguous()
    with torch.autocast(device_type='cuda', dtype=autocast_dtype):
        features = encoder(images)
    return features


# Clean train images (for the probe) and clean test images, as uint8 tensors on the GPU
clean_train_data = np.load(args.clean_npz)
test_data = np.load(args.test_npz)
clean_train_images = torch.from_numpy(clean_train_data['x']).to(device)
clean_train_labels = torch.from_numpy(clean_train_data['y']).long().to(device)
test_images = torch.from_numpy(test_data['x']).to(device)
test_labels = torch.from_numpy(test_data['y']).long().to(device)

evaluation_results = evaluate_encoder(encode_fn, clean_train_images, clean_train_labels,
                                      test_images, test_labels, probe_epochs=args.probe_epochs)
eval_minutes = (time.time() - evaluation_start_time) / 60
print(f"Linear probe: {evaluation_results['linear_probe_acc']:.2f}% | "
      f"k-NN: {evaluation_results['knn_acc']:.2f}% | RankMe: {evaluation_results['rankme']:.1f}")


# ---------- Save the encoder (same keys as the SimCLR encoder.pt) ----------
# Short dataset name: 'cifar10_clean.npz' -> 'clean', 'cifar10_random.npz' -> 'random'
dataset_name = os.path.basename(args.train_npz)
dataset_name = dataset_name.replace('cifar10_', '').replace('.npz', '')

encoder_checkpoint = {
    'encoder': encoder.state_dict(),
    'method': 'mae',
    'dataset': dataset_name,
    'seed': args.seed,
    'epochs': args.epochs,
    'epochs_completed': epoch_number + 1,
    'config': {
        'img_size': image_size,
        'patch_size': patch_size,
        'embed_dim': embedding_dim,
        'depth': encoder_depth,
        'num_heads': encoder_num_heads,
        'mlp_ratio': mlp_ratio,
        'global_pool': 'avg',
    },
}
torch.save(encoder_checkpoint, os.path.join(args.out_dir, 'encoder.pt'))


# ---------- Save results.json (same fields as SimCLR) ----------
results = {
    'method': 'mae',
    'train_npz': os.path.basename(args.train_npz),
    'seed': args.seed,
    'linear_probe_acc': evaluation_results['linear_probe_acc'],
    'knn_acc': evaluation_results['knn_acc'],
    'rankme': evaluation_results['rankme'],
    'feat_dim': evaluation_results['feat_dim'],
    'train_gpu_minutes': round(train_gpu_minutes, 2),
    'epochs_completed': epoch_number + 1,
    'eval_minutes': round(eval_minutes, 2),
    'final_loss': final_loss,
    'device': str(device),
    'torch': torch.__version__,
    'args': vars(args),
}
with open(os.path.join(args.out_dir, 'results.json'), 'w') as results_file:
    json.dump(results, results_file, indent=2)

print('Saved encoder.pt, results.json and log.csv to', args.out_dir)