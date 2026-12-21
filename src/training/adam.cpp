#include "adam.h"
#include <torch/optim/adam.h>

#include <memory>
#include <stdexcept>
#include <torch/utils.h>
#include <utility>
#include <vector>

namespace slm {

Adam::Adam(std::vector<torch::Tensor> parameters, torch::optim::AdamOptions options)
    : Optimizer(std::move(parameters),
                std::make_unique<torch::optim::AdamOptions>(options)) {
    for (const auto& group : param_groups()) {
        for (const auto& parameter : group.params()) {
            state_for(parameter);
        }
    }
}

torch::optim::AdamParamState& Adam::state_for(const torch::Tensor& parameter) {
    // tensor handles that share the same TensorImpl share the same optimizer state.
    auto& entry = state()[parameter.unsafeGetTensorImpl()];
    if (!entry) {
        auto moments = std::make_unique<torch::optim::AdamParamState>();
        moments->step(0);
        moments->exp_avg(torch::zeros_like(parameter));
        moments->exp_avg_sq(torch::zeros_like(parameter));
        entry = std::move(moments);
    }
    return static_cast<torch::optim::AdamParamState&>(*entry);
}

torch::Tensor Adam::step(LossClosure closure) {
    torch::NoGradGuard no_grad;

    for (auto& group: this->param_groups()) {
        for (auto& parameter : group.params()) {
            auto& state = state_for(parameter);
            // TODO: my back hurts ;-;
        }
    }

    throw std::logic_error("slm::Adam::step is not implemented");
}

}  // namespace slm
