"""
Step 2: Bigram 语言模型（基线）
目标：最简单的"下一个字符预测"，只看当前字符，不看上下文
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# ── 数据准备（复用 step1）────────────────────────────────────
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
decode = lambda l: "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

block_size = 8
batch_size = 16


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x, y


# ── Bigram 模型 ───────────────────────────────────────────────
class BigramLM(nn.Module):
    def __init__(self):
        super().__init__()
        # 每个 token 直接查表得到下一个 token 的 logits
        # 形状：(vocab_size, vocab_size)
        self.embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, x, targets=None):
        # x: (B, T)  →  logits: (B, T, vocab_size)
        # logits 是模型的预测
        logits = self.embedding(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
            print("loss:", loss.item())
            print("logits:", logits.shape)
            print("targets:", targets.shape)
        return logits, loss

    def generate(self, x, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(x)
            logits = logits[:, -1, :]  # 只取最后一个时间步
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            x = torch.cat([x, next_token], dim=1)
        return x


# ── 训练 ──────────────────────────────────────────────────────
model = BigramLM()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

print("── 训练前生成（随机）──")
ctx = torch.zeros((1, 1), dtype=torch.long)
print(repr(decode(model.generate(ctx, 100)[0].tolist())))

print("\n── 开始训练 ──")
for step in range(3000):
    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        # 估算验证损失
        with torch.no_grad():
            xv, yv = get_batch("val")
            _, val_loss = model(xv, yv)
        print(
            f"  step {step:4d}  train_loss={loss.item():.4f}  val_loss={val_loss.item():.4f}"
        )

print("\n── 训练后生成 ──")
ctx = torch.zeros((1, 1), dtype=torch.long)
print(repr(decode(model.generate(ctx, 200)[0].tolist())))

print(
    """
关键观察：
- Bigram 只看"当前字符"预测下一个，完全没有上下文
- 生成结果有点像英文字母的随机拼凑，没有真正的语义
- 下一步：引入注意力机制，让每个 token 能看到前面所有 token
"""
)
