"""
Step 4: 完整 Transformer（多头注意力 + FFN + 残差 + LayerNorm + Dropout）
目标：把所有组件组装成一个真正的 Transformer 语言模型
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ── 超参数 ────────────────────────────────────────────────────
block_size = 32
batch_size = 16
n_embed    = 64
n_head     = 4       # 多头数量，每头维度 = n_embed / n_head = 16
n_layer    = 3       # Transformer 块的层数
dropout    = 0.1
lr         = 3e-3
max_steps  = 5000

# ── 数据 ──────────────────────────────────────────────────────
text = """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil,
Must give us pause.
""".strip()

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y

# ── 组件 1：单个注意力头 ──────────────────────────────────────
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.W_q = nn.Linear(n_embed, head_size, bias=False)
        self.W_k = nn.Linear(n_embed, head_size, bias=False)
        self.W_v = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        wei = Q @ K.transpose(-2, -1) * (K.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.drop(wei)
        return wei @ V

# ── 组件 2：多头注意力 ────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    """并行运行 n_head 个注意力头，拼接后投影回 n_embed"""
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_head * head_size, n_embed)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.drop(self.proj(out))

# ── 组件 3：前馈网络（FFN）────────────────────────────────────
class FFN(nn.Module):
    """每个 token 独立的两层 MLP，内部维度扩大 4 倍"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

# ── 组件 4：Transformer 块 ────────────────────────────────────
class Block(nn.Module):
    """
    Pre-Norm 结构：
      x = x + Attention(LayerNorm(x))   # 通信
      x = x + FFN(LayerNorm(x))         # 计算
    残差连接让梯度可以直接流过，解决深层网络训练难题
    """
    def __init__(self):
        super().__init__()
        head_size = n_embed // n_head
        self.attn = MultiHeadAttention(n_head, head_size)
        self.ffn  = FFN()
        self.ln1  = nn.LayerNorm(n_embed)
        self.ln2  = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # 残差 + 注意力
        x = x + self.ffn(self.ln2(x))   # 残差 + FFN
        return x

# ── 完整模型 ──────────────────────────────────────────────────
class TransformerLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embed)
        self.pos_emb   = nn.Embedding(block_size, n_embed)
        self.blocks    = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_final  = nn.LayerNorm(n_embed)
        self.lm_head   = nn.Linear(n_embed, vocab_size)

    def forward(self, x, targets=None):
        B, T = x.shape
        tok = self.token_emb(x)
        pos = self.pos_emb(torch.arange(T))
        x = tok + pos                    # (B, T, n_embed)
        x = self.blocks(x)               # n_layer 个 Transformer 块
        x = self.ln_final(x)
        logits = self.lm_head(x)         # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, x, max_new_tokens):
        for _ in range(max_new_tokens):
            x_cond = x[:, -block_size:]
            logits, _ = self(x_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            x = torch.cat([x, next_tok], dim=1)
        return x

# ── 训练 ──────────────────────────────────────────────────────
model = TransformerLM()
n_params = sum(p.numel() for p in model.parameters())
print(f"模型参数量: {n_params:,}")
print(f"架构: {n_layer} 层 × {n_head} 头 × {n_embed} 维")

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

@torch.no_grad()
def estimate_loss():
    model.eval()
    losses = {}
    for split in ['train', 'val']:
        ls = []
        for _ in range(20):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            ls.append(loss.item())
        losses[split] = sum(ls) / len(ls)
    model.train()
    return losses

print("\n── 开始训练（完整 Transformer）──")
for step in range(max_steps + 1):
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 1000 == 0:
        losses = estimate_loss()
        print(f"  step {step:5d}  train={losses['train']:.4f}  val={losses['val']:.4f}")

print("\n── 生成结果 ──")
model.eval()
ctx = torch.zeros((1, 1), dtype=torch.long)
print(decode(model.generate(ctx, 300)[0].tolist()))

print(f"""
── 架构回顾 ──
输入 tokens
  → token_emb + pos_emb          # 嵌入 + 位置编码
  → Block × {n_layer}                    # {n_layer} 个 Transformer 块
      每块：LayerNorm → MultiHeadAttn → 残差
            LayerNorm → FFN → 残差
  → LayerNorm → lm_head          # 输出 logits
  → softmax → 采样下一个 token
""")
