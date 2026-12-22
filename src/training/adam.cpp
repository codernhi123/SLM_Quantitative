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
            // noted the fomula cuz I cant remember Adam
            auto& state = state_for(parameter);
            auto& options = static_cast<torch::optim::AdamOptions&>(group.options());
            // g_t = grad(f_t(parameter_t-1)), the parameter here should be f_t(...) already ?
            if (!parameter.grad().defined()) continue;
            auto g = parameter.grad();
            auto [beta1, beta2] = options.betas();

            // m_i (direction) = betas_1 * m_i-1 + (1 - betas_1)*g_t
            state.exp_avg() = beta1 * state.exp_avg() + (1 - beta1) * g;
            // v_i (magnitude) = betas_2 * v_i-1 + (1 - betas_2)*g_t^2
            state.exp_avg_sq() = beta2 * state.exp_avg_sq() + (1 - beta2) * (g * g);

            state.step()++;
            auto exp_avg_hat = state.exp_avg() / double(1 - pow(beta1, state.step()));
            auto exp_avg_sq_hat = state.exp_avg_sq() / double(1 - pow(beta2, state.step()));
            parameter.sub_(options.lr() * (exp_avg_hat / (sqrt(exp_avg_sq_hat) + options.eps())));
        }
    }
    return {};
}

}  // namespace slm
