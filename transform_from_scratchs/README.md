# Transformer from Scratch

从零实现 Transformer 语言模型的四步实验。

## 实验结果对比

| 步骤 | 模型 | val_loss | 说明 |
|------|------|----------|------|
| Step 2 | Bigram | ~3.1 | 只看当前字符，无上下文 |
| Step 3 | 单头注意力 | 过拟合 | 数据集太小，需要 Dropout |
| Step 4 | 完整 Transformer | 过拟合 | 数据集太小（545 tokens），模型记住了训练集 |

> 注：数据集只有 545 个 token，模型 15 万参数，严重过拟合是预期现象。
> 换成更大数据集（如 Tiny Shakespeare ~1MB）val_loss 可降到 1.5 左右。

## 文件说明

- `step1_data.py` — 字符级分词器、批量采样
- `step2_bigram.py` — Bigram 基线，只用 Embedding 表
- `step3_attention.py` — 单头自注意力 + 位置编码
- `step4_transformer.py` — 完整 Transformer（多头 + FFN + 残差 + LayerNorm + Dropout）

## 架构图（Step 4）

```
输入 token ids  (B, T)
      ↓
token_emb + pos_emb  →  (B, T, 64)
      ↓
┌─────────────────────┐
│  Block × 3          │
│  ┌───────────────┐  │
│  │ LayerNorm     │  │
│  │ MultiHeadAttn │  │  ← 4头 × 16维，因果掩码
│  │ + 残差        │  │
│  ├───────────────┤  │
│  │ LayerNorm     │  │
│  │ FFN (×4 扩展) │  │  ← 64→256→64，ReLU
│  │ + 残差        │  │
│  └───────────────┘  │
└─────────────────────┘
      ↓
LayerNorm → lm_head  →  logits (B, T, vocab_size)
      ↓
softmax → 采样 → 下一个 token
```

## 关键概念

- **因果掩码**：下三角矩阵，让每个 token 只能看到自己和之前的 token
- **缩放点积**：除以 `sqrt(head_size)` 防止 softmax 饱和
- **残差连接**：`x = x + sublayer(x)`，梯度高速公路
- **Pre-Norm**：LayerNorm 放在子层之前，训练更稳定
- **Dropout**：随机置零防止过拟合

## 运行方式

```bash
python3 step1_data.py
python3 step2_bigram.py
python3 step3_attention.py
python3 step4_transformer.py
```
