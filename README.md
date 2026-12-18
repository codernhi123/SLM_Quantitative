# SLM_Quantitative

A tiny BERT-style encoder written from scratch in C++, trained to classify
financial headlines as positive, negative or neutral.

LibTorch is used only for tensors and autograd. Attention, LayerNorm,
positional encoding and the encoder block are written by hand:
`torch::nn::MultiheadAttention` and `torch::nn::TransformerEncoder` are banned.

The project is assisted with Claude Code for guidance.
## Setup

You need CMake 3.18+, a C++20 compiler and LibTorch (CPU build is enough).

Get LibTorch one of two ways:

- Download the C++ (LibTorch) zip for your platform from https://pytorch.org/get-started/locally/ and unzip it.
- Or `pip install torch` and use the copy bundled with it:
  `python -c "import torch; print(torch.utils.cmake_prefix_path)"`

Then build and run the tests:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows add `--config Release` to the last two commands.