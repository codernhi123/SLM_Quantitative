#pragma once

#include <torch/torch.h>

namespace slm {
    
//  y = gamma * (x - mean) / sqrt(var + eps) + beta
class LayerNormImpl : public torch::nn::Module {
public:
    explicit LayerNormImpl(int64_t d_model, double eps = 1e-5);
    torch::Tensor forward(const torch::Tensor& x);
    // Learnable parameters, both [d_model]. Public for testing.
    torch::Tensor gamma, beta;
private:
    double _eps = 1e-5;
};
TORCH_MODULE(LayerNorm);

torch::Tensor add_norm(const torch::Tensor& residual,
                       const torch::Tensor& sublayer_output,
                       LayerNorm& norm);

}
