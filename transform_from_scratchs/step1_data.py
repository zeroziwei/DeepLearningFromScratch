"""
Step 1: 字符级分词器 + 数据加载
目标：理解 token 是什么，以及训练数据的格式
"""
import torch

# ── 1. 准备数据 ──────────────────────────────────────────────
# 用一段简单的中文/英文文本作为训练数据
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

# ── 2. 构建词汇表 ─────────────────────────────────────────────
chars = sorted(set(text))
vocab_size = len(chars)
print(f"词汇表大小: {vocab_size}")
print(f"字符集: {''.join(chars)}")

# 字符 <-> 整数 映射
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# ── 3. 编码整个数据集 ─────────────────────────────────────────
data = torch.tensor(encode(text), dtype=torch.long)
print(f"\n数据总长度: {len(data)} tokens")
print(f"前20个token: {data[:20].tolist()}")
print(f"解码回来: '{decode(data[:20].tolist())}'")

# ── 4. 训练/验证集划分 ────────────────────────────────────────
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
print(f"\n训练集: {len(train_data)} tokens")
print(f"验证集: {len(val_data)} tokens")

# ── 5. 理解训练样本的格式 ─────────────────────────────────────
block_size = 8  # 上下文长度
print(f"\n── 训练样本示例（block_size={block_size}）──")
x = train_data[:block_size]
y = train_data[1:block_size + 1]
for t in range(block_size):
    context = x[:t + 1].tolist()
    target = y[t].item()
    print(f"  输入: {decode(context)!r:20s} → 预测: {decode([target])!r}")

# ── 6. 批量采样函数 ───────────────────────────────────────────
torch.manual_seed(42)
batch_size = 4

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y

xb, yb = get_batch('train')
print(f"\n── 批量数据形状 ──")
print(f"x shape: {xb.shape}  (batch_size={batch_size}, block_size={block_size})")
print(f"y shape: {yb.shape}")
print(f"\nx[0] = {decode(xb[0].tolist())!r}")
print(f"y[0] = {decode(yb[0].tolist())!r}  (x[0] 向右偏移一位)")
