#pragma once

#include <torch/torch.h>

namespace slm {

struct AttentionResult {
    torch::Tensor output;   // [batch, query_len, value_dim]
    torch::Tensor weights;  // [batch, query_len, key_len], each row sums to 1
};

// Scaled dot-product attention (single head, no learned weights yet).
//
//   query: [batch, query_len, dim]
//   key:   [batch, key_len,   dim]
//   value: [batch, key_len,   value_dim]
//   key_padding_mask: optional bool tensor [batch, key_len];
//                     true marks a padding token that must get zero weight.
AttentionResult scaled_dot_product_attention(
        const torch::Tensor& query,
        const torch::Tensor& key,
        const torch::Tensor& value,
        const torch::Tensor& key_padding_mask = {});

}
