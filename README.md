# SLM_Quantitative

A tiny BERT-style encoder written from scratch in C++, trained to classify
financial headlines as positive, negative or neutral.

LibTorch is used only for tensors and autograd. Attention, LayerNorm,
positional encoding and the encoder block are written by hand:
`torch::nn::MultiheadAttention` and `torch::nn::TransformerEncoder` are banned.

The project is assisted with Claude Code for guidance.
## Setup

You need CMake 3.18+ and a C++20 compiler. `libtorch/` is gitignored, so a
fresh clone has no LibTorch and you have to fetch it first.

### 1. Get LibTorch

This is a C++ project, so you want the **LibTorch C++ zip**, not the Python
package. From the repo root:

```sh
curl -L -o libtorch.zip \
  "https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip"
unzip -q libtorch.zip        # creates ./libtorch
rm libtorch.zip
```

167 MB. `cxx11-abi` is the right variant on modern Linux; the `pre-cxx11`
build is for old toolchains. For other platforms or a newer release, see
https://pytorch.org/get-started/locally/ (pick LibTorch + C++ + CPU) or list
what is available with:

```sh
curl -s https://download.pytorch.org/libtorch/cpu/ \
  | grep -oE 'libtorch-cxx11-abi-shared-with-deps-[0-9.]+%2Bcpu\.zip'
```

Do **not** use `pip install torch` for this. On Debian and Ubuntu it fails
with `error: externally-managed-environment` (PEP 668), and even inside a
venv it pulls a multi-gigabyte wheel just to get the same C++ libraries.

### 2. Build and test

```sh
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_PREFIX_PATH="$PWD/libtorch"
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

Day to day, only the last two commands are needed. Re-run `cmake -S . -B build`
only when `build/` is missing or you add a file to `CMakeLists.txt`.

`CMAKE_EXPORT_COMPILE_COMMANDS` writes `build/compile_commands.json`, which
clangd finds on its own. Without it clangd reports `undeclared identifier
'torch'` on every file.

Each suite is also a plain executable that prints a `[PASS]`/`[FAIL]` line per
test, which is more useful than ctest while implementing:

```sh
./build/test_encoder_block
```

On Windows add `--config Release` to the build and test commands.

### Reference values

`scripts/make_encoder_reference.py` regenerates the expected numbers in the
LayerNorm and encoder-block tests. It is standard-library only, so any
`python3` runs it with nothing installed:

```sh
python3 scripts/make_encoder_reference.py
```

`scripts/make_reference.py` covers the attention tests but needs NumPy, which
is not installed here.