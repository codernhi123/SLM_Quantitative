#pragma once

#include <torch/torch.h>

namespace slm {

// [batch, seq_len, d_model] -> [batch, d_model]. Each sequence starts with [CLS].
torch::Tensor cls_pool(const torch::Tensor& encoded);

class ClassifierHeadImpl : public torch::nn::Module {
public:
    ClassifierHeadImpl(int64_t d_model, int64_t num_classes);

    // [batch, d_model] -> [batch, num_classes] raw scores (logits).
    torch::Tensor forward(const torch::Tensor& pooled);

    torch::Tensor weight;  // [d_model, num_classes], randomly initialized
    torch::Tensor bias;    // [num_classes], initially zero
};
TORCH_MODULE(ClassifierHead);

}
