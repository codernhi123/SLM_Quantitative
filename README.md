# SLM_Quantitative

A tiny BERT-style encoder written from scratch in C++20, designed to classify
financial headlines as positive, negative or neutral.

The encoder and classifier are implemented. The next milestone is training
on a toy task that asks whether the first token after `[CLS]` appears again
later in the sequence.

The project uses LibTorch for tensors, autograd and module registration.
Attention, LayerNorm, positional encoding and the encoder block are
hand-written. The project excludes built-in attention and transformer layers.

Codex have assisted with guidance with Libtorch API and testing/visualization, I am still reponsible for the main design/architectural code.

Kudos to 3B1B for awesome NeuralNet/Transformer and Cross-Entropy/Compression series.

## Setup

Use Linux or WSL with GCC, C++20 support and CMake 3.20 or newer. The
`ctest --test-dir` command below requires CMake 3.20. On Windows, run these
commands inside WSL. Several source files use the GCC header `bits/stdc++.h`.

### 1. Configure with LibTorch

From the repository root, choose one of the following options.

**Existing PyTorch installation**

A PyTorch installation includes the C++ libraries and CMake configuration.
Activate the virtual environment containing PyTorch, then run the following
command. [PyTorch C++ installation guide](https://docs.pytorch.org/cppdocs/installing.html)

```sh
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
```

**Standalone LibTorch archive**

For a CPU-only Linux x86-64 build, download and extract LibTorch into the
gitignored `libtorch/` directory. This example uses version 2.7.1.

```sh
curl -fL -o libtorch.zip \
  "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip"
unzip -q libtorch.zip
cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/libtorch"
```

### 2. Build and test

```sh
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

CMake exports `build/compile_commands.json` for clangd. Each test suite can
also run directly to show individual results, for example
`./build/test_encoder_block`.

### Toy data generator

Keep the generator source in `src/training/toygen/` and generated datasets in the
gitignored `data/` directory. Include the header as `"training/toygen/data_generator.h"`.
CMake compiles `src/training/toygen/data_generator.cpp` into the `slm` library.
Run `./build/slm_train` to train and evaluate BERT on the toy task.

### Financial PhraseBank

Run `python3 scripts/prepare_phrasebank.py` to download and prepare the
[Financial PhraseBank v1.0 dataset](https://huggingface.co/datasets/takala/financial_phrasebank)
by Malo et al. (2014), licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
The script uses the Python standard library and caches the archive in
`data/phrasebank/` alongside the original license and documentation.

The script uses the 50% agreement set, normalizes whitespace, merges
case-insensitive duplicates and excludes conflicting labels. It writes
three deterministic, class-stratified UTF-8 files with a header and two
tab-separated columns, `label` and `sentence`. Labels are 0 (negative),
1 (neutral) and 2 (positive).

Fit the tokenizer and model on `train.tsv` (3,870 sentences). Use
`validation.tsv` (483) for tuning and reserve `test.tsv` (483) for final
comparisons.

### Reference values

The LayerNorm and encoder-block reference script uses the Python standard
library. The attention reference script requires NumPy. Run each command
with a Python interpreter that has the required dependencies.

```sh
python3 scripts/make_encoder_reference.py
python3 scripts/make_reference.py
```
