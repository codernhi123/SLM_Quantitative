#pragma once

#include <torch/types.h>
#include <bits/stdc++.h>

namespace slm {

// Returns int64 IDs [batch_size, seq_len] and labels [batch_size].
// ID 0 is [CLS]. Label 1 means the ID at position 1 appears again later.
// seq_len includes [CLS]. All positions are occupied, so no mask is needed.
std::pair<torch::Tensor, torch::Tensor> token_ids_gen(
    int64_t batch_size, int64_t seq_len, int64_t vocab_size, std::mt19937& rng);

}  // namespace slm
