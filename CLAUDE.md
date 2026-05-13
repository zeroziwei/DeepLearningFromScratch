# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Educational deep learning implementation in pure Python/NumPy, based on the book "深度学习入门：基于Python的理论与实现" (Deep Learning from Scratch). Builds neural network concepts progressively from perceptrons to CNNs — no deep learning frameworks used.

## Setup & Commands

```bash
# Install dependencies (uses uv)
uv sync

# Run any chapter script directly
python ch04/train_neuralnet.py
python ch07/train_convnet.py

# Run main entry point (placeholder)
uv run main.py
```

Python 3.13 required. Dependencies: `matplotlib` (NumPy is a transitive dep).

## Architecture

### Layer-Based Design (`common/`)

All neural network components follow a consistent interface:
- `forward(x)` — computes output, caches inputs needed for backward pass
- `backward(dout)` — computes and returns upstream gradient

Layers are composed in `OrderedDict` for sequential forward/backward passes.

Key files:
- `common/layers.py` — Affine, ReLU, Sigmoid, SoftmaxWithLoss, Dropout, BatchNorm, Convolution, Pooling
- `common/functions.py` — activation and loss functions (NumPy-level, no layer wrapping)
- `common/optimizer.py` — SGD, Momentum, Nesterov, AdaGrad, RMSprop, Adam
- `common/gradient.py` — numerical gradient for correctness checking
- `common/util.py` — `im2col`/`col2im` for convolution as matrix multiply
- `common/trainer.py` — training loop abstraction (mini-batch, epoch tracking, accuracy)

### Network Classes

- `TwoLayerNet` — simple 2-layer FC network (defined per-chapter in early chapters, then in `common/`)
- `MultiLayerNet` — configurable FC network with optional dropout, batch norm, weight decay
- `SimpleConvNet` — basic CNN (ch07)
- `DeepConvNet` — deeper CNN with batch normalization (ch08)

### Chapter Progression

Each chapter is self-contained with runnable scripts. Later chapters import from `common/` and `dataset/`. The chapter scripts are the primary way to run experiments — there are no tests.

### Dataset

`dataset/mnist.py` auto-downloads and caches MNIST on first use. Returns normalized float32 arrays or one-hot labels depending on arguments.
