#include "training/train.h"

#include <bits/stdc++.h>
#include <complex>
#include <stdexcept>
#include <torch/nn/functional/loss.h>
#include <torch/types.h>
#include <torch/utils.h>

namespace slm {

double train_step(slm::Bert &model, torch::optim::Optimizer& optimizer,
    const torch::Tensor& token_ids, const torch::Tensor& labels,
    const torch::Tensor& key_padding_mask) {
    /*
        ill fastforward in bert, then the using cross-entropy (Pr[B, Q_i] = softmax([B, num_classes])) 
        as loss function (P_i = indicator function (1 as correctly labeled, 0 as cooked)).
        Props to 3B1B for the goodie video!

        P/s: lol ill just use libtorch API anyway since it has less overhead, and im lazy to write my own autograd.
    */
    optimizer.zero_grad();
    auto logits = model->forward(token_ids, key_padding_mask);
    auto loss = torch::nn::functional::cross_entropy(logits, labels);
    double loss_val = loss.item<double>();
    loss.backward();
    optimizer.step();
    return loss_val;
}

double train_epoch(slm::Bert &model, torch::optim::Optimizer& optimizer,
    const DataSource& data_source, int64_t batch_cnt) {

    if (batch_cnt <= 0) {
        throw std::invalid_argument("batch_cnt cannot be 0 or undefined");
    }
    model->train();
    double sum = 0.0;
    for (int64_t i = 0; i < batch_cnt; i++) {
        auto [token_ids, labels] = data_source();
        sum += slm::train_step(model, optimizer, token_ids, labels); 
    }
    return sum / double(batch_cnt);
}

double eval(slm::Bert &model, 
    const torch::Tensor &validation_ids, const torch::Tensor &labels) {
    
    model->eval();
    torch::NoGradGuard no_grad;
    auto logits = model->forward(validation_ids);
    auto matches = (logits.argmax(1)).eq(labels).to(torch::kFloat32);
    auto match_value = matches.mean();
    return match_value.item<double>();
}

}
