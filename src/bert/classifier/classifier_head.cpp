#include "bert/classifier/classifier_head.h"

#include <stdexcept>

namespace slm {

torch::Tensor cls_pool(const torch::Tensor& encoded) {
    return encoded.select(1, 0);
}

ClassifierHeadImpl::ClassifierHeadImpl(int64_t d_model, int64_t num_classes) {
    torch::Scalar scale = 1/std::sqrt(d_model);
    weight = register_parameter("weight", torch::randn({d_model, num_classes}) * scale);
    bias = register_parameter("bias", torch::zeros({num_classes}));
}

torch::Tensor ClassifierHeadImpl::forward(const torch::Tensor& pooled) {
    return pooled.matmul(weight) + bias;
}

}
