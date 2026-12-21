#pragma once

#include <torch/torch.h>

namespace slm {

class TokenEmbeddingImpl : public torch::nn::Module {
public:
    TokenEmbeddingImpl(int64_t vocab_size, int64_t d_model);

    // int64 IDs [batch, seq_len] -> token vectors [batch, seq_len, d_model].
    torch::Tensor forward(const torch::Tensor& ids);

    // [vocab_size, d_model]
    torch::Tensor weight;
};
TORCH_MODULE(TokenEmbedding);

}
