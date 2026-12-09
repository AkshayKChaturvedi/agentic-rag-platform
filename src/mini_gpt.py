import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

class SelfAttentionHead(nn.Module):
    """Single head of causal (masked) scaled dot-product self-attention."""

    def __init__(self, embed_dim: int, head_size: int, block_size: int):
        super().__init__()
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)
        # Lower-triangular mask prevents future tokens from leaking into past positions
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape  # Batch, Time (seq len <= block_size), Channels (embed_dim)
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # TODO (Step 1): Compute raw attention scores: (q @ k^T) / sqrt(head_size)
        # Hint: k.transpose(-2, -1) turns (B, T, head_size) into (B, head_size, T)
        #       Resulting shape of wei should be (B, T, T)
        head_size = k.shape[-1]
        wei = (q @ k.transpose(-2, -1)) / (head_size ** 0.5)

        # TODO (Step 2): Mask future tokens with -inf, then apply F.softmax(..., dim=-1)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)

        # TODO (Step 3): Weighted sum of values: wei @ v -> shape (B, T, head_size)
        out = wei @ v
        return out, wei

class MultiHeadAttention(nn.Module):
    """Multiple causal self-attention heads running in parallel + output projection."""

    def __init__(self, num_heads: int, embed_dim: int, block_size: int):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        head_size = embed_dim // num_heads
        self.heads = nn.ModuleList(
            [SelfAttentionHead(embed_dim, head_size, block_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Concatenate outputs from all heads along the feature dimension (-1)
        out = torch.cat([h(x)[0] for h in self.heads], dim=-1)
        return self.proj(out)

if __name__ == "__main__":
    # 2 sequences, 4 tokens each, 8-dimensional embeddings
    x = torch.randn(2, 4, 8)
    head = SelfAttentionHead(embed_dim=8, head_size=4, block_size=8)
    out, weights = head(x)

    print("Input shape              :", x.shape)
    print("Single-head output       :", out.shape)      # Expected: torch.Size([2, 4, 4])
    print("Attention weights (seq 0):\n", weights[0].detach().round(decimals=3))

    mha = MultiHeadAttention(num_heads=2, embed_dim=8, block_size=8)
    mha_out = mha(x)
    print("Multi-head output        :", mha_out.shape)  # Expected: torch.Size([2, 4, 8])