"""Prints the reference values hard-coded in tests/test_attention.cpp.

Plain NumPy, so the expected numbers do not depend on the code under test.
Run: python3 scripts/make_reference.py
"""
import numpy as np

np.set_printoptions(precision=8, suppress=True, floatmode="fixed")

# One sentence (batch = 1), 3 tokens, 4 dimensions per token.
Q = np.array([[1.0, 0.0, 2.0, -1.0],
              [0.5, 1.5, -1.0, 0.0],
              [-2.0, 1.0, 0.0, 1.0]])
K = np.array([[0.0, 1.0, 1.0, 0.0],
              [1.0, -1.0, 0.5, 2.0],
              [-0.5, 0.0, 1.5, 1.0]])
V = np.array([[1.0, 2.0, 3.0, 4.0],
              [-1.0, 0.0, 1.0, 0.5],
              [2.0, -2.0, 0.0, 1.0]])


def attention(Q, K, V, pad=None):
    scores = Q @ K.T / np.sqrt(Q.shape[-1])
    if pad is not None:
        scores[:, pad] = -np.inf          # padded keys can never be attended to
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)    # softmax over keys
    return w @ V, w


for name, pad in [("no mask", None), ("middle token is padding", np.array([False, True, False]))]:
    out, w = attention(Q, K, V, pad)
    print(f"--- {name} ---\nweights:\n{w}\noutput:\n{out}\n")


# ---------------------------------------------------------------------------
# Multi-head attention (tests/test_multi_head_attention.cpp).
# Batch of 2 sentences, 3 tokens, d_model = 4, 2 heads of 2 dimensions.
# Weights are applied as x @ W; head h owns columns h*d_head:(h+1)*d_head.

X = np.stack([Q, K])                       # reuse the numbers above: [2, 3, 4]
Wq = np.array([[0.5, -0.5, 1.0, 0.0],
               [0.0, 1.0, -1.0, 0.5],
               [1.0, 0.0, 0.5, -0.5],
               [-0.5, 0.5, 0.0, 1.0]])
Wk = np.array([[1.0, 0.0, -0.5, 0.5],
               [0.5, -1.0, 0.0, 1.0],
               [0.0, 0.5, 1.0, 0.0],
               [-1.0, 0.0, 0.5, 0.5]])
Wv = np.array([[0.0, 1.0, 0.5, -1.0],
               [1.0, 0.0, -0.5, 0.0],
               [0.5, 0.5, 0.0, 1.0],
               [0.0, -1.0, 1.0, 0.5]])
Wo = np.array([[1.0, 0.5, 0.0, 0.0],
               [0.0, 1.0, 0.5, 0.0],
               [0.0, 0.0, 1.0, 0.5],
               [0.5, 0.0, 0.0, 1.0]])
HEADS = 2


def multi_head(X, pads):
    d_head = X.shape[-1] // HEADS
    outputs, weights = [], []
    for x, pad in zip(X, pads):            # one sentence at a time
        q, k, v = x @ Wq, x @ Wk, x @ Wv
        heads, ws = [], []
        for h in range(HEADS):
            cols = slice(h * d_head, (h + 1) * d_head)
            o, w = attention(q[:, cols], k[:, cols], v[:, cols], pad)
            heads.append(o)
            ws.append(w)
        outputs.append(np.concatenate(heads, axis=-1) @ Wo)
        weights.append(np.stack(ws))
    return np.stack(outputs), np.stack(weights)


def as_cpp(a):
    rows = a.reshape(-1, a.shape[-1])
    return ",\n".join(", ".join(f"{v:.8f}" for v in r) for r in rows)


no_pad = [None, None]
# Sentence 0 has no padding; in sentence 1 the last token is padding.
pad = [None, np.array([False, False, True])]
for name, pads in [("multi-head, no mask", no_pad),
                   ("multi-head, sentence 1 has its last token padded", pad)]:
    out, w = multi_head(X, pads)
    print(f"--- {name} ---\nweights [2, 2, 3, 3]:\n{as_cpp(w)}\noutput [2, 3, 4]:\n{as_cpp(out)}\n")
