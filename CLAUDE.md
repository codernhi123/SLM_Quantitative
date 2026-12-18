# SLM_Quantitative - A toy project for resume (tailored to AI and Quant roles)

## What this is

A learning project (for fun only -- no commercial or research use tied): a tiny BERT-style (encoder-only) transformer written from
scratch in C++, trained to classify financial headlines as positive, negative
or neutral. Target length is 1-2 weeks.

The owner watched the 3Blue1Brown deep-learning series and wants to turn that
understanding into code. The point is to write attention and the transformer
by hand, not to ship a model.

## Rules for helping

- The owner writes the core model code themselves. Do not implement
  `src/encoder/attention.cpp` or other model layers for them unless they ask.
  Prefer hints, reviews, explanations and tests.
- When asked to explain, use the `explain` skill: elaborate, no spoilers.
- Setup, build files, tests, data loading and debugging build errors are fine
  to do directly.
- Keep answers concise, backed by evidence (a test, a number, a paper), and
  easy to read.

## Technical decisions

- Language: C++20.
- Library: LibTorch, used only for tensors and autograd.
- Banned in `src/`: `torch::nn::MultiheadAttention`,
  `torch::nn::TransformerEncoder` and any other built-in attention. Attention,
  LayerNorm, positional encoding and the encoder block are hand-written.
- Model size: 2 layers, 4 heads, 64-dimensional embeddings (CPU-trainable).
- Tokenizer: word-level, vocabulary of the top few thousand words. No BPE.
- Data: Financial PhraseBank (about 4.8k labelled sentences).
- Environment: WSL (Linux) on Windows, repo at
  `/home/finnick/SLM_Quantitative`. Use the Linux LibTorch build.
- Rejected alternative: Eigen with hand-written backpropagation (would spend
  the whole two weeks on gradients).

## Build and test

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build
ctest --test-dir build --output-on-failure
```

`pip install torch` also provides LibTorch:
`python -c "import torch; print(torch.utils.cmake_prefix_path)"`.

## Layout

- `src/encoder/attention.h`, `src/encoder/attention.cpp`: scaled dot-product attention.
- `tests/test_attention.cpp`: five tests (reference values, padding mask, rows
  sum to 1, uniform attention on identical keys, gradient flow). No test
  framework; plain `main` registered with CTest.
- `src/encoder/multi_head_attention.h`, `src/encoder/multi_head_attention.cpp`: multi-head
  self-attention, built on top of `scaled_dot_product_attention`.
- `tests/test_multi_head_attention.cpp`: eight tests (indivisible `d_model`
  throws, parameters registered, shapes and rows sum to 1, one head equals
  single-head attention, reference values with and without a per-sentence
  padding mask, padded keys get zero weight in every head, gradient flow).
- `src/encoder/add_norm.h`, `src/encoder/add_norm.cpp`: hand-written `LayerNorm` (a
  `torch::nn::Module` with `gamma` and `beta`) plus the free function
  `add_norm(residual, sublayer_output, norm)`, which returns
  `norm(residual + sublayer_output)`.
- `tests/test_add_norm.cpp`: ten tests (parameters registered and start at
  gamma 1 / beta 0, each token normalised to mean 0 and variance 1, the
  variance is the biased one, gamma scales and beta shifts, reference values,
  each token normalised independently, a constant input stays finite,
  gradient flow, `add_norm(x, y) == norm(x + y)`, and the residual passes a
  gradient).
- `src/encoder/encoder_block.h`, `src/encoder/encoder_block.cpp`: the post-norm encoder block,
  built on `MultiHeadAttention` and `add_norm`.
- `tests/test_encoder_block.cpp`: twelve tests (12 parameters registered
  including submodules, shapes and attention rows sum to 1, reference values
  with and without a per-sentence padding mask, the mask reaches the
  attention, both residual connections present, the MLP is per-token,
  attention actually mixes tokens, padded slots cannot change real tokens,
  the output is normalised, blocks stack, gradients reach all 12 parameters).
- `scripts/make_reference.py`: NumPy version of the formula that produced the
  expected numbers in the attention tests. It does **not** cover LayerNorm or
  the encoder block; those tests' numbers are hard-coded without a generator
  in the repo. (The LayerNorm ones were checked against an independent NumPy
  computation and agree to 5e-9.)

## Status

Days 1-3 are done, and the encoder block is built: all four suites pass
(5/5, 8/8, 10/10, 12/12). What is left in days 4-6 is the toy task - the
embedding, positional encoding, pooling and a 2-class head, then the training
loop, in that order, since the loop needs something to train.

- `scaled_dot_product_attention` is implemented and matches the NumPy
  reference to 1e-6, with and without a padding mask.
- `MultiHeadAttention` is implemented as a `torch::nn::Module`: one
  `[d_model, d_model]` matrix per projection, activations reshaped into
  heads *after* the matmul (the weights themselves are never split), and
  the padding mask broadcast across heads.
- LibTorch comes from a Python venv at `~/venvs/torch`, so configure with:

  ```sh
  cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
  ```

  `CMAKE_EXPORT_COMPILE_COMMANDS` is what stops clangd reporting
  `undeclared identifier 'torch'`; it writes `build/compile_commands.json`,
  which clangd finds on its own.
- `scripts/make_reference.py` needs NumPy, which the torch venv does not
  have. Run it with `/usr/bin/python3`.
- `LayerNorm` uses the **biased** (population) variance and puts eps inside
  the square root, read from the constructor. `Tensor::var` defaults to the
  unbiased form and its `correction` default has changed between versions, so
  the tests compute the moments by hand instead of calling it.
- `EncoderBlock` is **post-norm**, as in the original BERT:

  ```
  normed1 = add_norm(x,       attention(x), norm1)   // norm1(x + attn)
  normed2 = add_norm(normed1, mlp(normed1), norm2)   // norm2(normed1 + mlp)
  ```

  The second residual carries `normed1`, not `x` - that is the detail to keep
  straight when reading or redrawing the block. Pre-norm (normalise on the way
  *into* each sublayer, leaving the residual path an identity) is the common
  modern alternative and trains without a warmup schedule; worth trying if the
  toy task will not converge.
- The feed-forward lives inside `EncoderBlock` as four parameters, `w_ff1`,
  `b_ff1`, `w_ff2`, `b_ff2`, with width `d_ff` as a constructor argument, not
  `4 * d_model` baked in. GELU is `torch::gelu`'s default, the exact erf form;
  the tanh approximation differs by ~1e-3 and would fail the 1e-6 reference
  tests.

## Roadmap

| Days | Build | Done when |
|---|---|---|
| 1-3 | Single-head, then multi-head self-attention with padding mask | **Done** - matches reference values to 1e-6 |
| 4-6 | Encoder block (attention, residuals, LayerNorm, MLP) **done**; embedding, positional encoding, pooling, head, then the training loop | ~100% on a toy task: "does the first token appear again later?" |
| 7-10 | Word-level tokenizer, PhraseBank training, classification head | Beats majority-class (~59% neutral) and bag-of-words baselines |
| 11-14 | Stretch: dump and plot per-head attention weights | Heads visibly attend to words like "profit", "fell", "rose" |

The toy task matters most: it can only be solved with attention, so
near-100% accuracy shows the implementation is correct. On real data a bug
and a weak model look the same.

## Out of scope (decided)

Trading signals, order-book data, reinforcement learning and Sharpe-based
rewards were dropped to keep the project to two weeks. A possible follow-up
is order book -> mid-price move prediction with the same encoder.