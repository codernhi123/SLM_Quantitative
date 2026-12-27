# Byte-level BPE tokenizer

**Next checkpoint:** Run the word-level PhraseBank baseline (experiment A) for comparison with experiment B.

## Checklist

| Status | Task | Checkpoint |
|---|---|---|
| Done | Linked list and training state | Insertion, merging, stale nodes, and capacity checks pass. Training state is local to each run. |
| Done | Vocabulary and merge ordering | IDs 0–2 are reserved, bytes use 3–258, and learned IDs start at 259. Frequency ties favor the smaller token ID pair. |
| Done | Train BPE | Counts respect sentence boundaries. Overlap handling, multiple merge rounds, early stopping, and retraining pass. |
| Done | Encode text | All 256 bytes, learned merge priorities, and the randomized reference cases pass. |
| Done | Save and load | Reloading reproduces the vocabulary size and encoded IDs. A malformed file leaves the active tokenizer intact. |
| Done | Save a PhraseBank tokenizer | Fit on `train.tsv` and saved under `data/tokenizer/`. All 483 validation sentences encoded identically after reload. |
| Done | PhraseBank batch smoke test | `./build/phrasebank_smoke` loaded the saved tokenizer, built a padded batch and completed one BERT update. |
| Done | Experiment B validation run | `./build/train_phrasebank` trained for 10 epochs. The best checkpoint reloaded with 43.9965% validation macro-F1 and 54.0373% accuracy at epoch 6. |
| Later | Decode token IDs | Round-trip UTF-8 text and inspect learned tokens. Useful for debugging and labeling attention heatmaps. |

## Tests

**18/20 BPE tests pass.** The UTF-8 round-trip and save/reload tests both reach the unfinished `decode()` stub. The save/load and encoding checks in the reload test succeed before that call.

```sh
cmake --build build --target test_bpe -j4
./build/test_bpe
```

For a separate build without LibTorch, use the following commands.

```sh
cmake -S . -B build/bpe-only -DBPE_ONLY=ON
cmake --build build/bpe-only -j4
./build/bpe-only/test_bpe
```
