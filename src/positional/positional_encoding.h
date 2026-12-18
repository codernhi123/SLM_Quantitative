#pragma once

#include <torch/torch.h>

namespace slm {

class PositionalEncodingImpl : public torch::nn::Module {
public:
    PositionalEncodingImpl(int64_t max_seq_len, int64_t d_model);

    // [batch, seq_len, d_model] -> [batch, seq_len, d_model]
    torch::Tensor forward(const torch::Tensor& token_embeddings);

    // [max_seq_len, d_model]
    torch::Tensor weight;
    int64_t max_seq_len = 0;
};
TORCH_MODULE(PositionalEncoding);

}
