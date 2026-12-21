#pragma once

#include <ATen/core/TensorBody.h>
#include <torch/optim/adam.h>

#include <vector>

namespace slm {

class Adam : public torch::optim::Optimizer {
public:
    explicit Adam(std::vector<torch::Tensor> parameters,
                  torch::optim::AdamOptions options = {});

    torch::Tensor step(LossClosure closure = nullptr) override;

private:
    // Each parameter has its own step counter, first moment and second moment.
    torch::optim::AdamParamState& state_for(const torch::Tensor& parameter);
};

}  // namespace slm
