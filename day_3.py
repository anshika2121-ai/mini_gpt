import torch
import torch.nn as nn
from torch.nn import functional as F

# 1. Dataset padhna (same as Day 2)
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

# 2. Batching Settings
torch.manual_seed(42)
batch_size = 32
block_size = 8

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - block_size, (batch_size,))
    x = torch.stack([src[i : i + block_size] for i in ix])
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])
    return x, y

# 3. Bigram Language Model
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)  # (B, T, C)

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
            logits, loss = self(idx)
            logits = logits[:, -1, :]                  # sirf last character ke scores
            probs = F.softmax(logits, dim=-1)          # scores ko probabilities mein badlo
            idx_next = torch.multinomial(probs, num_samples=1)  # 1 next char pick karo
            idx = torch.cat((idx, idx_next), dim=1)    # use aage jod do
        return idx

model = BigramLanguageModel(vocab_size)

# Training se PEHLE ka output aur loss
xb, yb = get_batch("train")
logits, loss = model(xb, yb)
print("Starting Loss (before training):", loss.item())
context = torch.zeros((1, 1), dtype=torch.long)
print("\n--- Generated BEFORE training ---")
print(decode(model.generate(context, max_new_tokens=100)[0].tolist()))

# 4. Training Loop
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for step in range(1000):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 200 == 0 or step == 999:
        print(f"Step {step:4d} | Loss: {loss.item():.4f}")

# Training ke BAAD ka output
print("\n--- Generated AFTER training ---")
print(decode(model.generate(context, max_new_tokens=100)[0].tolist()))