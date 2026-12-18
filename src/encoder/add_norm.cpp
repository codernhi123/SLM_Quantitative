#include "encoder/add_norm.h"

#include <bits/stdc++.h>
#include <torch/torch.h>

namespace slm {

LayerNormImpl::LayerNormImpl(int64_t d_model, double eps) {
    gamma = register_parameter("gamma", torch::ones({d_model}));
    beta = register_parameter("beta", torch::zeros({d_model}));
    this->_eps = eps;
}

torch::Tensor LayerNormImpl::forward(const torch::Tensor& x) {
    torch::Tensor mean = x.mean(-1, true);
    torch::Tensor var = x.var(-1, false, true);
    torch::Tensor norm = (x - mean) / sqrt(var + _eps);
    return gamma * norm + beta;
}

torch::Tensor add_norm(const torch::Tensor& residual,
                       const torch::Tensor& sublayer_output,
                       LayerNorm& norm) {
    torch::Tensor res = residual + sublayer_output;
    return norm->forward(res);
}

}
