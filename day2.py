# 1. Dataset padho
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("Total characters:", len(text))

# 2. Unique characters nikal kar vocabulary banao
chars = sorted(list(set(text)))
vocab_size = len(chars)
print("Vocab size:", vocab_size)
print("Unique chars:", "".join(chars))

# 3. Character <-> Number mapping (stoi & itos)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]          # string -> numbers
decode = lambda l: "".join([itos[i] for i in l]) # numbers -> string

# 4. Chhota test
sample = text[:20]
encoded = encode(sample)
print("\nOriginal:", repr(sample))
print("Encoded :", encoded)
print("Decoded :", repr(decode(encoded)))

import torch

# 1. Pure text ko encode karke PyTorch tensor mein badlo
data = torch.tensor(encode(text), dtype=torch.long)
print("Total data shape:", data.shape, "| dtype:", data.dtype)

# 2. Data ko 90% train aur 10% validation mein split karo
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# 3. (B, T) Batching Settings
torch.manual_seed(42)
batch_size = 4   # B: ek baar mein kitne chunks
block_size = 8   # T: ek chunk ki length (context)

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - block_size, (batch_size,))
    x = torch.stack([src[i : i + block_size] for i in ix])
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])
    return x, y

xb, yb = get_batch("train")
print("\nxb shape (B, T):", xb.shape)
print("yb shape (B, T):", yb.shape)
print("\nxb (inputs):\n", xb)
print("\nyb (targets):\n", yb)

# 4. Pehle chunk ko text mein dekh kar verify karo
print("\n--- First chunk check ---")
print("Input X :", repr(decode(xb[0].tolist())))
print("Target y:", repr(decode(yb[0].tolist())))