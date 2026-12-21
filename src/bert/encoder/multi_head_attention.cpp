#include "bert/encoder/multi_head_attention.h"
#include "bert/encoder/attention.h"
#include <bits/stdc++.h>

#include <stdexcept>

namespace slm {

MultiHeadAttentionImpl::MultiHeadAttentionImpl(int64_t d_model, int64_t num_heads) {
    if (d_model % num_heads != 0) {
        throw std::invalid_argument("d_model is not divisible by num_heads");
    }
    d_head = d_model / num_heads;
    this->num_heads = num_heads;
    torch::Scalar scale = 1/std::double_t(std::sqrt(d_model));
    w_q = register_parameter("w_q", torch::randn({d_model, d_model}) * scale);
    w_k = register_parameter("w_k", torch::randn({d_model, d_model}) * scale);
    w_v = register_parameter("w_v", torch::randn({d_model, d_model}) * scale);
    w_o = register_parameter("w_o", torch::randn({d_model, d_model}) * scale);
}

MultiHeadResult MultiHeadAttentionImpl::forward(const torch::Tensor& x, const torch::Tensor& key_padding_mask) {
    auto batch = x.size(0);
    auto sql_len = x.size(1);
    auto mh_query = x.matmul(w_q).reshape({batch, sql_len, num_heads, d_head}).transpose(1, 2);
    auto mh_key = x.matmul(w_k).reshape({batch, sql_len, num_heads, d_head}).transpose(1, 2);
    auto mh_value = x.matmul(w_v).reshape({batch, sql_len, num_heads, d_head}).transpose(1, 2);
    auto padding_mask = (key_padding_mask.defined()) ? key_padding_mask.unsqueeze(1) : torch::Tensor();
    auto ans = slm::scaled_dot_product_attention(mh_query, mh_key, mh_value, padding_mask);
    auto output = ans.output.transpose(1, 2).reshape({batch, sql_len, num_heads * d_head});
    output = output.matmul(w_o);
    return {output, ans.weights};
}

}
