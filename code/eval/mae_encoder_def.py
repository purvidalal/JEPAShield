# Copied verbatim from code/mae/train_mae.py (ViTTinyEncoder), with depth/heads as arguments.
import torch
import torch.nn as nn
image_size = 32
patch_size = 4
number_of_patches = (image_size // patch_size) ** 2   # 8 x 8 = 64
embedding_dim = 192
encoder_num_heads = 3
mlp_ratio = 4
cifar_mean = [0.4914, 0.4822, 0.4465]
cifar_std = [0.2470, 0.2435, 0.2616]
encoder_depth = 12
class ViTTinyEncoder(nn.Module):
    def __init__(self, depth=12, num_heads=3):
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
        for block_number in range(depth):
            block = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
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
