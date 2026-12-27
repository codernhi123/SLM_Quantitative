<p align="center">
  <img src="assets/banner.png" alt="SLM_Quantitative Banner" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-0D1117?style=flat-square&labelColor=0D1117&color=FACC15" alt="C++20">
  <img src="https://img.shields.io/badge/LibTorch-tensors%20%26%20autograd-0D1117?style=flat-square&labelColor=0D1117&color=38BDF8" alt="LibTorch">
  <img src="https://img.shields.io/badge/CMake-3.20%2B-0D1117?style=flat-square&labelColor=0D1117&color=94A3B8" alt="CMake 3.20+">
  <img src="https://img.shields.io/badge/CTest-8%20suites-0D1117?style=flat-square&labelColor=0D1117&color=22C55E" alt="CTest 8 Suites">
</p>

# SLM_Quantitative

A tiny BERT-style (encoder-only) transformer written from scratch in C++20 to
classify financial headlines as negative, neutral, or positive.

LibTorch is used strictly for tensors, autograd, and module registration.
Attention, multi-head self-attention, LayerNorm, positional encoding, the
encoder block, and the Adam optimizer are all hand-written — built-in layers
such as `torch::nn::MultiheadAttention` and `torch::nn::TransformerEncoder` are
excluded.

## Architecture

```text
token_ids [B, T]
    │
    ▼
TokenEmbedding + PositionalEncoding  ──► [B, T, d_model]
    │
    ▼
┌───────────────────────────────────────────────┐
│  EncoderBlock × N  (Post-Norm)                │
│   1. MultiHeadAttention + key_padding_mask    │
│   2. Add & Norm (hand-written LayerNorm)      │
│   3. Feed-Forward (Linear → GELU → Linear)    │
│   4. Add & Norm (hand-written LayerNorm)      │
└───────────────────────────────────────────────┘
    │
    ▼
ClassifierHead ([CLS] pooling → logits) ──► [B, num_classes]
```

Default configuration in `src/main.cpp` (`slm::BertConfig`):

| Hyperparameter | Value | Notes |
| --- | --- | --- |
| `d_model` | `64` | Embedding / residual width |
| `num_heads` | `4` | Per-head dim = `16` |
| `d_ff` | `256` | Feed-forward hidden width (exact `torch::gelu`) |
| `num_layers` | `2` | Post-norm `EncoderBlock` stack |
| `max_seq_len` | `16` | Toy-task sequence length |
| `vocab_size` | `32` | Toy-task vocabulary size |
| `num_classes` | `2` / `3` | `2` for toy task, `3` for PhraseBank |
| Optimizer | `slm::Adam` | `lr = 1e-3`, `betas = (0.9, 0.999)`, `eps = 1e-8` |

## Status

| Stage | Scope | State |
| --- | --- | --- |
| Core Encoder | Scaled dot-product & multi-head attention with padding mask, `LayerNorm` (biased variance), post-norm `EncoderBlock` | Done |
| Model & Optimizer | `TokenEmbedding`, `PositionalEncoding`, `[CLS]` `ClassifierHead`, `Bert`, hand-written `Adam` | Done |
| Verification | 8 CTest unit-test suites checked against Python/NumPy reference values | Done |
| Toy Task & Data | Synthetic repeat-token generator, training loop (`slm_train`), Financial PhraseBank split script | Done |
| Real Pretraining | Custom tokenizer (`src/tokenizer/`) and PhraseBank classification (`negative` / `neutral` / `positive`) | In progress |
| Stretch | Pruning and inference optimization (P99 sub-100 microseconds target) | Planned |

## Repository Layout

```text
├── assets/
│   └── banner.png
├── scripts/
│   ├── make_encoder_reference.py   # Stdlib reference values (LayerNorm, encoder block)
│   ├── make_reference.py           # NumPy reference values (attention)
│   └── prepare_phrasebank.py       # Downloads & splits Financial PhraseBank v1.0
├── src/
│   ├── bert/
│   │   ├── bert.{h,cpp}
│   │   ├── classifier/classifier_head.{h,cpp}
│   │   ├── encoder/
│   │   │   ├── add_norm.{h,cpp}
│   │   │   ├── attention.{h,cpp}
│   │   │   ├── encoder_block.{h,cpp}
│   │   │   └── multi_head_attention.{h,cpp}
│   │   ├── positional/positional_encoding.{h,cpp}
│   │   └── tokenizer/token_embedding.{h,cpp}
│   ├── tokenizer/bpe.{h,cpp}       # In progress
│   ├── training/
│   │   ├── adam.{h,cpp}
│   │   ├── train.{h,cpp}
│   │   └── toygen/data_generator.{h,cpp}
│   └── main.cpp
└── tests/
    ├── test_add_norm.cpp
    ├── test_attention.cpp
    ├── test_bert.cpp
    ├── test_classifier_head.cpp
    ├── test_encoder_block.cpp
    ├── test_multi_head_attention.cpp
    ├── test_positional_encoding.cpp
    └── test_token_embedding.cpp
```

## Build & Test

Requires Linux or WSL with GCC (C++20; several sources include `bits/stdc++.h`)
and CMake 3.20 or newer (needed for `ctest --test-dir`).

### 1. Configure with LibTorch

From the repository root, activate a Python environment that has PyTorch
installed ([PyTorch C++ installation guide](https://docs.pytorch.org/cppdocs/installing.html))
and configure:

```sh
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
```

<details>
<summary>Alternative: Standalone LibTorch archive (CPU x86-64)</summary>

Downloads and extracts LibTorch 2.7.1 into the gitignored `libtorch/` directory:

```sh
curl -fL -o libtorch.zip \
  "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip"
unzip -q libtorch.zip
cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/libtorch"
```

</details>

### 2. Build and run tests

```sh
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

CMake exports `build/compile_commands.json` for `clangd`. Individual suites can
be run directly to inspect test output, e.g. `./build/test_encoder_block`.

## Training & Data

### Toy Task

The sanity-check task asks whether the first token after `[CLS]` appears again
later in the sequence — a problem that requires both positional encoding and
attention.

- Generator source: `src/training/toygen/data_generator.{h,cpp}` (include as
  `"training/toygen/data_generator.h"`).
- Generated datasets belong in the gitignored `data/` directory.
- Train and evaluate:

```sh
./build/slm_train
```

### Financial PhraseBank

Run `scripts/prepare_phrasebank.py` (Python standard library only) to download
and prepare [Financial PhraseBank v1.0](https://huggingface.co/datasets/takala/financial_phrasebank)
by Malo et al. (2014), licensed under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The
archive, license, and original documentation are cached under
`data/phrasebank/`.

```sh
python3 scripts/prepare_phrasebank.py
```

The script uses the 50% agreement set, normalizes whitespace, merges
case-insensitive duplicates, and excludes conflicting labels. It writes three
deterministic, class-stratified UTF-8 TSV files with header `label\tsentence`
(`0` = negative, `1` = neutral, `2` = positive):

| Split | Sentences | Purpose |
| --- | ---: | --- |
| `train.tsv` | 3,870 | Fit tokenizer and model |
| `validation.tsv` | 483 | Hyperparameter tuning |
| `test.tsv` | 483 | Final evaluation |

### Experiment B

From the repository root, use the full LibTorch build to fit the BPE tokenizer
and train the three-class model.

```sh
cmake --build build --target train_tokenizer train_phrasebank -j4
./build/train_tokenizer
./build/train_phrasebank
```

The trainer runs 10 epochs and prints training loss, validation accuracy,
and validation macro-F1 after each epoch. It saves the weights with the
highest validation macro-F1 to `data/checkpoints/phrasebank_b.pt` and checks
the score again after reloading.

### Reference Value Scripts

<details>
<summary>Regenerating test reference values</summary>

`make_encoder_reference.py` uses only the Python standard library;
`make_reference.py` requires NumPy.

```sh
python3 scripts/make_encoder_reference.py
python3 scripts/make_reference.py
```

</details>

## Credits

- **3Blue1Brown** — the Neural Networks / Transformers and Cross-Entropy /
  Compression series inspired this from-scratch build.
- **Tooling note** — AI coding assistants (Codex, etc.) helped with LibTorch
  API guidance, TDD test scaffolding, and dataset prep scripts. Core model
  architecture and implementation are written by hand.
