#include "bert/encoder/encoder_block.h"
#include "bert/encoder/add_norm.h"

#include <ATen/ops/gelu.h>

namespace slm {

EncoderBlockImpl::EncoderBlockImpl(int64_t d_model, int64_t num_heads, int64_t d_ff) {
    this->d_ff = d_ff;
    // modules
    attn = register_module("attn", MultiHeadAttention(d_model, num_heads));
    norm1 = register_module("norm1", LayerNorm(d_model, 1e-5));
    norm2 = register_module("norm2", LayerNorm(d_model, 1e-5));
    // parameters
    torch::Scalar scale1 = 1/sqrt(d_model);
    w_ff1 = register_parameter("w_ff1", torch::randn({d_model, d_ff}) * scale1);
    b_ff1 = register_parameter("b_ff1", torch::zeros({d_ff}));
    torch::Scalar scale2 = 1/sqrt(d_ff);
    w_ff2 = register_parameter("w_ff2", torch::randn({d_ff, d_model}) * scale2);
    b_ff2 = register_parameter("b_ff2", torch::zeros({d_model}));
}

EncoderBlockResult EncoderBlockImpl::forward(const torch::Tensor& x,
                                             const torch::Tensor& key_padding_mask) {
    auto self_attn = attn->forward(x, key_padding_mask);
    // 1st add&norm
    auto normed1 = slm::add_norm(x, self_attn.output, norm1);
    // MLP
    auto mlp = normed1.matmul(w_ff1) + b_ff1; // 1st linear layer
    mlp = torch::gelu(mlp);
    mlp = mlp.matmul(w_ff2) + b_ff2; // 2nd linear layer
    // 2nd add&norm
    auto normed2 = slm::add_norm(normed1, mlp, norm2);
    return {normed2, self_attn.weights};
}

}
