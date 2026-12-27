# Byte-level BPE tokenizer

**Next checkpoint — go from 6/20 to 9/20.** Start in [bpe.cpp](src/tokenizer/bpe.cpp).
Make the first three tests below pass before tackling a merge. The other 61 project tests pass.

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

## 1. Start with a tokenizer that has zero learned rules

| Status | Task | Hint and checkpoint |
|---|---|---|
| Next | [Initial vocabulary size](tests/test_bpe.cpp#L126) | Count the IDs available today. A fresh tokenizer has 259 even if its budget is 2,048. |
| Open | [Minimum budget](tests/test_bpe.cpp#L131) | The budget includes special IDs and bytes. Reject 258 with `std::invalid_argument`. At 259 there is no room for a merge. |
| Open | [No mergeable pairs](tests/test_bpe.cpp#L138) | Treat each line of the training string as a separate sentence. Empty and single-byte sentences produce no pairs. |

## 2. Train on tiny examples

A replacement combines one occurrence. A round processes all valid occurrences of the winning pair.
The tests inspect the learned rules directly so you can finish training before writing the encoder.

| Status | Task | Hint and checkpoint |
|---|---|---|
| Open | Initialize [TrainState](src/tokenizer/bpe.h#L82) | Start each training run fresh. Count only adjacent bytes within a sentence. Record their starts in left-to-right order. |
| Open | [One round](tests/test_bpe.cpp#L146) | In `aaaaabcbcbc`, count four overlapping `aa` starts. Only two replacements fit. A budget of 260 permits one learned rule. |
| Open | [Boundaries and early stop](tests/test_bpe.cpp#L152) | Training on `ab` and `cd` on separate lines should learn two rules. No `bc` pair crosses the line break. |
| Open | [Neighbor updates and stale entries](tests/test_bpe.cpp#L159) | After a merge, compare the old and new neighbors. A live node can have a stale pair. Check heap counts against current frequencies. |
| Open | [Repeated pairs](tests/test_bpe.cpp#L165) | Trace ten consecutive `a` bytes. After the first round, five merged tokens have four adjacent pairs. Check their order. |
| Open | [Retraining](tests/test_bpe.cpp#L171) | Train twice on different text. Check that only the latest rules remain. Repeating a corpus should reproduce its IDs. |

## 3. Use the trained tokenizer

| Status | Task | Hint and checkpoint |
|---|---|---|
| Open | [Encode bytes](tests/test_bpe.cpp#L182) | Preserve all 256 byte values, including NUL and bytes above 127. The caller adds special IDs. |
| Open | [Choose by rank](tests/test_bpe.cpp#L194) | When `bc` was learned before `ab`, encoding `abc` should yield `a, bc`. Keep the vocabulary fixed. |
| Open | [Handle overlaps](tests/test_bpe.cpp#L202) | With only `aa → X`, five `a` bytes become `X X a`. |
| Open | [Check against a reference](tests/test_bpe.cpp#L208) | Compare merge order and encoding against ten fixed randomized examples. |
| Open | [Decode](tests/test_bpe.cpp#L257) | Round-trip empty input, punctuation, repeated bytes and UTF-8 text exactly. |
| Open | [Save and load](tests/test_bpe.cpp#L265) | A fresh instance should reproduce the same vocabulary, IDs and decoded text. Leave training-only memory behind. |
| Later | Fit on PhraseBank | Read only the sentence column of `train.tsv`. Check capacity for 495,921 bytes plus any boundary storage. Measure compression, memory and encoding latency. |

## Completed

| Status | Component | Verified |
|---|---|---|
| Done | [List storage](src/tokenizer/bpe.h#L32) | Both traversal directions, insertion and the 499,998-token capacity limit. |
| Done | [Single merge](src/tokenizer/bpe.h#L54) | Stable left index, dead right node, repeated merges, invalid indices and sentinel protection. |
| Done | [Heap ordering](src/tokenizer/bpe.h#L84) | Highest frequency first, then lexicographically smallest token ID pair. |
| Done | [State layout](src/tokenizer/bpe.h#L82) | List, heap and maps grouped separately from the tokenizer's private merge table. |
| Done | [ID layout and interface](src/tokenizer/bpe.h#L98) | CLS 0, UNK 1, PAD 2, bytes 3–258, learned IDs starting at 259. |
| Done | [TDD setup](tests/test_bpe.cpp) | Standalone C++20 target, method stubs and 20 tests. The first six pass. |
