"""Prints the reference values hard-coded in tests/test_add_norm.cpp and
tests/test_encoder_block.cpp.

Standard library only -- no NumPy -- so it runs on a bare system python3:

    python3 scripts/make_encoder_reference.py

Every formula is written out by hand (no library layer_norm, no library gelu),
so the expected numbers do not come from LibTorch or from the code under test.
As a self-check, the multi-head section below is recomputed here and compared
against the values already hard-coded in tests/test_multi_head_attention.cpp,
which are known to pass. If the matmul/softmax helpers were wrong, that check
fails first.

Convention, matching src/bert/encoder/multi_head_attention.cpp: weights act on the right,
as `x @ W`, so a weight matrix is [in_features, out_features]. That is the
transpose of what torch::nn::Linear stores.
"""
import math

D, H, FF = 4, 2, 8          # d_model, num_heads, feed-forward hidden size
EPS = 1e-5

# --- the same inputs as tests/test_multi_head_attention.cpp -----------------
Q = [[1.0, 0.0, 2.0, -1.0],
     [0.5, 1.5, -1.0, 0.0],
     [-2.0, 1.0, 0.0, 1.0]]
K = [[0.0, 1.0, 1.0, 0.0],
     [1.0, -1.0, 0.5, 2.0],
     [-0.5, 0.0, 1.5, 1.0]]
V = [[1.0, 2.0, 3.0, 4.0],
     [-1.0, 0.0, 1.0, 0.5],
     [2.0, -2.0, 0.0, 1.0]]
X = [Q, K]                  # [2, 3, 4]: 2 sentences, 3 tokens, 4 dimensions
Y = [V, Q]                  # a second [2, 3, 4] tensor, for add_norm

Wq = [[0.5, -0.5, 1.0, 0.0],
      [0.0, 1.0, -1.0, 0.5],
      [1.0, 0.0, 0.5, -0.5],
      [-0.5, 0.5, 0.0, 1.0]]
Wk = [[1.0, 0.0, -0.5, 0.5],
      [0.5, -1.0, 0.0, 1.0],
      [0.0, 0.5, 1.0, 0.0],
      [-1.0, 0.0, 0.5, 0.5]]
Wv = [[0.0, 1.0, 0.5, -1.0],
      [1.0, 0.0, -0.5, 0.0],
      [0.5, 0.5, 0.0, 1.0],
      [0.0, -1.0, 1.0, 0.5]]
Wo = [[1.0, 0.5, 0.0, 0.0],
      [0.0, 1.0, 0.5, 0.0],
      [0.0, 0.0, 1.0, 0.5],
      [0.5, 0.0, 0.0, 1.0]]

# --- new parameters, chosen so every value is exact in binary floating point -
Wff1 = [[((i * FF + j) % 7 - 3) / 4.0 for j in range(FF)] for i in range(D)]
bff1 = [((j % 5) - 2) / 8.0 for j in range(FF)]
Wff2 = [[((i * D + j) % 5 - 2) / 4.0 for j in range(D)] for i in range(FF)]
bff2 = [((j % 3) - 1) / 8.0 for j in range(D)]
g1 = [1.0 + (i % 3) / 4.0 for i in range(D)]        # LayerNorm 1 scale
b1 = [((i % 2) * 2 - 1) / 8.0 for i in range(D)]    # LayerNorm 1 shift
g2 = [1.0 - (i % 4) / 8.0 for i in range(D)]        # LayerNorm 2 scale
b2 = [((i % 3) - 1) / 8.0 for i in range(D)]        # LayerNorm 2 shift


# --- small matrix helpers ---------------------------------------------------
def matmul(A, B):
    inner, cols = len(B), len(B[0])
    return [[math.fsum(A[i][t] * B[t][j] for t in range(inner))
             for j in range(cols)] for i in range(len(A))]


def transpose(A):
    return [list(row) for row in zip(*A)]


def add(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def add_bias(A, bias):
    return [[v + bias[j] for j, v in enumerate(row)] for row in A]


def softmax(row):
    top = max(row)
    e = [math.exp(v - top) for v in row]
    total = math.fsum(e)
    return [v / total for v in e]


# --- the formulas under test ------------------------------------------------
def attention(q, k, v, pad=None):
    scale = 1.0 / math.sqrt(len(q[0]))
    weights = []
    for row in matmul(q, transpose(k)):
        scaled = [s * scale for s in row]
        if pad is not None:                 # padded keys can never be attended to
            scaled = [-math.inf if pad[j] else s for j, s in enumerate(scaled)]
        weights.append(softmax(scaled))
    return matmul(weights, v), weights


def multi_head(x, pad=None):
    d_head = D // H
    q, k, v = matmul(x, Wq), matmul(x, Wk), matmul(x, Wv)
    heads, ws = [], []
    for h in range(H):                      # head h owns columns h*d_head:(h+1)*d_head
        lo, hi = h * d_head, (h + 1) * d_head
        o, w = attention([r[lo:hi] for r in q], [r[lo:hi] for r in k],
                         [r[lo:hi] for r in v], pad)
        heads.append(o)
        ws.append(w)
    joined = [[v for h in range(H) for v in heads[h][t]] for t in range(len(x))]
    return matmul(joined, Wo), ws


def layer_norm(x, gamma, beta, eps=EPS):
    """Normalises each token's own D numbers, not across tokens or sentences."""
    out = []
    for row in x:
        n = len(row)
        mu = math.fsum(row) / n
        var = math.fsum((v - mu) ** 2 for v in row) / n   # biased: divides by n
        inv = 1.0 / math.sqrt(var + eps)                  # eps inside the sqrt
        out.append([gamma[i] * (row[i] - mu) * inv + beta[i] for i in range(n)])
    return out


def gelu(v):
    """Exact GELU, the erf form -- what torch::gelu computes by default."""
    return 0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0)))


def encoder_block(x, pad=None):
    """Post-norm, as in the original BERT: LayerNorm comes after each add."""
    attn, ws = multi_head(x, pad)
    h = layer_norm(add(x, attn), g1, b1)                  # Add & Norm 1
    hidden = [[gelu(v) for v in row] for row in add_bias(matmul(h, Wff1), bff1)]
    ff = add_bias(matmul(hidden, Wff2), bff2)             # MLP, per token
    return layer_norm(add(h, ff), g2, b2), ws             # Add & Norm 2


# --- printing ---------------------------------------------------------------
def as_cpp(rows_3d):
    """Flattens to one C++ initialiser line per innermost row."""
    flat = []

    def walk(a):
        if isinstance(a[0], list):
            for sub in a:
                walk(sub)
        else:
            flat.append(", ".join(f"{v:.8f}" for v in a))
    walk(rows_3d)
    return ",\n".join(flat)


def check(got, want, what):
    worst = 0.0
    fa, fb = [], []

    def flat(a, out):
        for v in a:
            flat(v, out) if isinstance(v, list) else out.append(v)
    flat(got, fa)
    flat(want, fb)
    assert len(fa) == len(fb), f"{what}: {len(fa)} values vs {len(fb)}"
    for a, b in zip(fa, fb):
        worst = max(worst, abs(a - b))
    status = "ok" if worst < 1e-6 else "MISMATCH"
    print(f"[self-check] {what}: worst difference {worst:.2e} -- {status}")
    assert worst < 1e-6, f"{what} does not match the known-good values"


# Known-good: copied from tests/test_multi_head_attention.cpp, which passes 8/8.
MH_OUTPUT_NO_MASK = [[[1.74738445, 1.61087191, 0.05543595, 1.24476890],
                      [0.30342190, -0.36767197, -0.93383598, -1.64315621],
                      [0.25287025, -1.14662365, -1.32331183, -1.74425950]],
                     [[1.12888729, 0.03570476, 1.01097404, 1.73983477],
                      [1.71589583, 0.18473793, 0.69780262, 2.37806957],
                      [1.22502802, 0.00500603, 0.88950880, 1.90220841]]]

PADS = [None, [False, False, True]]   # sentence 1's last token is padding

print(__doc__.strip().splitlines()[0])
print()

# Self-check: do the helpers reproduce the multi-head numbers already in the repo?
check([multi_head(x)[0] for x in X], MH_OUTPUT_NO_MASK, "multi-head output, no mask")
print()

print("=== parameters to paste into the tests ===")
for name, value in [("Wff1 [4,8]", Wff1), ("bff1 [8]", [bff1]),
                    ("Wff2 [8,4]", Wff2), ("bff2 [4]", [bff2]),
                    ("gamma1 [4]", [g1]), ("beta1 [4]", [b1]),
                    ("gamma2 [4]", [g2]), ("beta2 [4]", [b2])]:
    print(f"--- {name} ---\n{as_cpp(value)}")
print()

print("=== tests/test_add_norm.cpp ===")
print(f"--- LayerNorm(X), gamma1/beta1, [2,3,4] ---\n"
      f"{as_cpp([layer_norm(x, g1, b1) for x in X])}")
print(f"--- add_norm(X, Y) = LayerNorm(X + Y), gamma1/beta1, [2,3,4] ---\n"
      f"{as_cpp([layer_norm(add(x, y), g1, b1) for x, y in zip(X, Y)])}")
print()

print("=== tests/test_encoder_block.cpp ===")
for label, pads in [("no mask", [None, None]),
                    ("sentence 1 has its last token padded", PADS)]:
    outs = [encoder_block(x, pad)[0] for x, pad in zip(X, pads)]
    ws = [encoder_block(x, pad)[1] for x, pad in zip(X, pads)]
    print(f"--- output [2,3,4], {label} ---\n{as_cpp(outs)}")
    print(f"--- weights [2,2,3,3], {label} ---\n{as_cpp(ws)}")
