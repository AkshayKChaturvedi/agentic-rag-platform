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

class FeedForward(nn.Module):
    """Position-wise MLP: expands embed_dim by 4x with GELU, then projects back."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """One full decoder block: Pre-LayerNorm + Multi-Head Attention + Residual + FFN."""

    def __init__(self, embed_dim: int, num_heads: int, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(num_heads, embed_dim, block_size)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffwd = FeedForward(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO (Day 4 - Step 1): Apply Pre-LayerNorm + Residual around self-attention and FFN
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Complete decoder-only Transformer language model."""

    def __init__(self, vocab_size: int, embed_dim: int, num_heads: int, num_layers: int, block_size: int):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads, block_size) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)                                    # (B, T, C)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, C)
        x = tok_emb + pos_emb                                                  # (B, T, C)
        x = self.blocks(x)                                                     # (B, T, C)
        x = self.ln_f(x)                                                       # (B, T, C)
        logits = self.lm_head(x)                                               # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # TODO (Day 4 - Step 2): Reshape logits to (B*T, vocab_size) and targets to (B*T),
            # then compute F.cross_entropy
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss =  F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Autoregressively sample new tokens given starting context `idx`."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]       # Crop context to max block_size
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                  # Focus only on the last time step
            probs = F.softmax(logits, dim=-1)          # Convert logits to probabilities
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)    # Append predicted token & repeat
        return idx


if __name__ == "__main__":
    corpus = (
        "Uber CashMatch AI automated bank reconciliation and saved $8.53M in revenue leakage. "
        "Gradient boosting and neural networks detect anomalies across payment ledgers. "
    ) * 20

    chars = sorted(list(set(corpus)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)

    block_size = 32
    model = MiniGPT(vocab_size=len(chars), embed_dim=64, num_heads=4, num_layers=2, block_size=block_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for step in range(300):
        ix = torch.randint(len(data) - block_size, (16,))
        xb = torch.stack([data[i : i + block_size] for i in ix])
        yb = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 60 == 0 or step == 299:
            print(f"Step {step:3d} | Cross-Entropy Loss: {loss.item():.4f}")

    prompt = torch.tensor([[stoi[c] for c in "Uber "]], dtype=torch.long)
    generated_ids = model.generate(prompt, max_new_tokens=80)[0].tolist()
    print("\nGenerated Text:\n" + "".join(itos[i] for i in generated_ids))