import torch
import torch.nn as nn
from torch.nn import functional as F

# 1. Dataset padhna (same as Day 2 & 3)
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# 2. Settings
torch.manual_seed(42)
batch_size = 32
block_size = 8
n_embd = 32   # Har character ko 32 numbers ke vector mein represent karenge

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - block_size, (batch_size,))
    x = torch.stack([src[i : i + block_size] for i in ix])
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])
    return x, y

# 3. Single Self-Attention Head (Q, K, V + Causal Masking)
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Future characters ko chhupane ke liye lower-triangular mask
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Step 1: Match (Q @ K) + scaling
        wei = q @ k.transpose(-2, -1) * (C ** -0.5)  # (B, T, T)
        # Step 2: Causal Mask (future tokens = -inf) + Softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        # Step 3: Combine (weights @ V)
        v = self.value(x)  # (B, T, head_size)
        out = wei @ v      # (B, T, head_size)
        return out

# 4. Mini GPT v1 (Embeddings + 1 Attention Head)
class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = Head(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                        # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T))         # (T, n_embd)
        x = tok_emb + pos_emb                                            # (B, T, n_embd)
        x = self.sa_head(x)                                              # Self-Attention lagaya!
        logits = self.lm_head(x)                                         # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]   # sirf last block_size (8) chars lo
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = MiniGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

# 5. Training Loop
for step in range(1500):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 300 == 0 or step == 1499:
        print(f"Step {step:4d} | Loss: {loss.item():.4f}")

# 6. Generated Output
context = torch.zeros((1, 1), dtype=torch.long)
print("\n--- Generated AFTER training (with Self-Attention) ---")
print(decode(model.generate(context, max_new_tokens=150)[0].tolist()))