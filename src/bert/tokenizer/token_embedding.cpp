#include "bert/tokenizer/token_embedding.h"

#include <bits/stdc++.h>

namespace slm {

TokenEmbeddingImpl::TokenEmbeddingImpl(int64_t vocab_size, int64_t d_model) {
    weight = register_parameter("weight", torch::randn({vocab_size, d_model}));
}

torch::Tensor TokenEmbeddingImpl::forward(const torch::Tensor& ids) {
    return weight.index({ids});
}

}
