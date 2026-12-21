#pragma once

#include <torch/torch.h>

#include "bert/encoder/add_norm.h"
#include "bert/encoder/multi_head_attention.h"

namespace slm {

struct EncoderBlockResult {
    torch::Tensor output;   // [batch, seq_len, d_model]
    torch::Tensor weights;  // [batch, num_heads, seq_len, seq_len], from the attention
};

class EncoderBlockImpl : public torch::nn::Module {
public:
    EncoderBlockImpl(int64_t d_model, int64_t num_heads, int64_t d_ff);

    //   x: [batch, seq_len, d_model]
    //   key_padding_mask: optional bool [batch, seq_len]; true marks padding.
    //                     Pass it straight through to the attention.
    EncoderBlockResult forward(const torch::Tensor& x,
                               const torch::Tensor& key_padding_mask = {});

    // Submodules and parameters, public for testing.
    MultiHeadAttention attn{nullptr};
    LayerNorm norm1{nullptr}, norm2{nullptr};
    torch::Tensor w_ff1, b_ff1, w_ff2, b_ff2;

private:
    int64_t d_model = 0, d_ff = 0;
};
TORCH_MODULE(EncoderBlock);

}
