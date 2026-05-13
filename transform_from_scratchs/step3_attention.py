"""
Step 3: 单头自注意力
目标：让每个 token 能"看到"前面所有 token，而不是只看自己
核心思想：Q·K 点积 → softmax → 加权聚合 V
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ── 数据（同前）────────────────────────────────────────────────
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

block_size = 32
batch_size = 16
n_embed = 32
head_size = 16  # 注意力头的维度

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y

# ── 先理解：词袋平均 vs 自注意力 ─────────────────────────────
print("── 直觉演示：词袋平均 ──")
T = 4
x_demo = torch.randn(T, 2)  # 4个token，每个2维
print("原始 x:")
print(x_demo)

# 方法1：手动循环（慢）
out_loop = torch.zeros_like(x_demo)
for t in range(T):
    out_loop[t] = x_demo[:t+1].mean(dim=0)

# 方法2：矩阵乘法（快，等价）
tril = torch.tril(torch.ones(T, T))
wei = tril / tril.sum(dim=-1, keepdim=True)  # 行归一化
out_matrix = wei @ x_demo

print("\n词袋平均（每个token = 自己+前面所有token的均值）:")
print(out_matrix)
print(f"两种方法结果相同: {torch.allclose(out_loop, out_matrix)}")

print("\n自注意力的改进：把固定的均匀权重换成 Q·K 计算出的数据依赖权重")

# ── 单头注意力模块 ────────────────────────────────────────────
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.W_q = nn.Linear(n_embed, head_size, bias=False)
        self.W_k = nn.Linear(n_embed, head_size, bias=False)
        self.W_v = nn.Linear(n_embed, head_size, bias=False)
        # 因果掩码：下三角矩阵，注册为 buffer（不参与梯度）
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        Q = self.W_q(x)  # (B, T, head_size)
        K = self.W_k(x)  # (B, T, head_size)
        V = self.W_v(x)  # (B, T, head_size)

        # 计算注意力权重
        scale = K.shape[-1] ** -0.5  # 1/sqrt(head_size)
        wei = Q @ K.transpose(-2, -1) * scale  # (B, T, T)

        # 因果掩码：未来位置置 -inf，softmax 后变 0
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)  # (B, T, T)

        # 加权聚合
        out = wei @ V  # (B, T, head_size)
        return out

# ── 带单头注意力的语言模型 ────────────────────────────────────
class SingleHeadLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embed)
        self.pos_emb = nn.Embedding(block_size, n_embed)
        self.head = Head(head_size)
        self.lm_head = nn.Linear(head_size, vocab_size)

    def forward(self, x, targets=None):
        B, T = x.shape
        tok = self.token_emb(x)                          # (B, T, n_embed)
        pos = self.pos_emb(torch.arange(T))              # (T, n_embed)
        x_emb = tok + pos                                # (B, T, n_embed)
        x_att = self.head(x_emb)                         # (B, T, head_size)
        logits = self.lm_head(x_att)                     # (B, T, vocab_size)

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
model = SingleHeadLM()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

print("\n── 开始训练（单头注意力）──")
for step in range(5000):
    xb, yb = get_batch('train')
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 1000 == 0:
        with torch.no_grad():
            xv, yv = get_batch('val')
            _, val_loss = model(xv, yv)
        print(f"  step {step:4d}  train_loss={loss.item():.4f}  val_loss={val_loss.item():.4f}")

print("\n── 生成结果 ──")
ctx = torch.zeros((1, 1), dtype=torch.long)
print(repr(decode(model.generate(ctx, 200)[0].tolist())))

print("""
关键观察：
- 加入位置编码后，模型知道每个 token 在序列中的位置
- 自注意力让每个 token 能"看到"前面所有 token 并选择性聚合
- val_loss 应比 Bigram (~3.1) 有所下降
- 下一步：多头注意力 + FFN + 残差 + LayerNorm = 完整 Transformer 块
""")
