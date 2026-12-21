#include "bert/encoder/attention.h"

#include <ATen/ops/_masked_softmax.h>
#include <ATen/ops/masked_fill.h>
#include <limits>
#include <bits/stdc++.h>
namespace slm {

AttentionResult scaled_dot_product_attention(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& key_padding_mask) {

    // [batch, query_len, dim] × [batch, dim, key_len] → [batch, query_len, key_len]
    auto key_t = key.transpose(-2, -1);
    auto QK_scores = torch::matmul(query, key_t) / std::sqrt(query.size(-1));
    if (key_padding_mask.defined()) {
        auto mask = key_padding_mask.unsqueeze(1);
        auto neg_inf = -std::numeric_limits<double>::infinity();
        QK_scores.masked_fill_(mask, neg_inf);
    }
    auto weights = torch::softmax(QK_scores, -1);
    auto output = torch::matmul(weights, value);
    return {output, weights};
}

}
