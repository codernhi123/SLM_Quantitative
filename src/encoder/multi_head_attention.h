#pragma once

#include <torch/torch.h>

namespace slm {

struct MultiHeadResult {
    torch::Tensor output;   // [batch, seq_len, d_model]
    torch::Tensor weights;  // [batch, num_heads, seq_len, seq_len], each row sums to 1
};

class MultiHeadAttentionImpl : public torch::nn::Module {
public:
    MultiHeadAttentionImpl(int64_t d_model, int64_t num_heads);
    MultiHeadResult forward(const torch::Tensor& x, const torch::Tensor& key_padding_mask = {});
    // Learnable parameters, public for testing.
    torch::Tensor w_q, w_k, w_v, w_o;
private:
    torch::Tensor mh_w_q, mh_w_k, mh_w_v, mh_w_o;
    int64_t d_head = 0, num_heads;
};
TORCH_MODULE(MultiHeadAttention);

}
