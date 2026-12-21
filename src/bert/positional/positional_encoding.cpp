#include "bert/positional/positional_encoding.h"

#include <bits/stdc++.h>
#include <stdexcept>

namespace slm {

PositionalEncodingImpl::PositionalEncodingImpl(int64_t max_seq_len, int64_t d_model) {
    weight = register_parameter("weight", torch::randn({max_seq_len, d_model}));
    this->max_seq_len = max_seq_len;
}

torch::Tensor PositionalEncodingImpl::forward(const torch::Tensor& token_embeddings) {
    if (token_embeddings.size(1) > max_seq_len) 
        throw std::invalid_argument("Exist sentence(s) that is/are longer than accepted");
    auto output = weight.slice(0, 0, (token_embeddings.size(1)));
    output = output.unsqueeze(0);
    output = token_embeddings + output;
    return output;
}

}
