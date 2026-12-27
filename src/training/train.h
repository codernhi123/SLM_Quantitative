#pragma once
#include "bert/bert.h"

#include <torch/optim/optimizer.h>
#include <torch/torch.h>
#include <functional>
#include <utility>
#include <cstdint>

namespace slm {

using Batch = std::pair<torch::Tensor, torch::Tensor>;
using DataSource = std::function<Batch()>;
    
double train_step(slm::Bert &model, torch::optim::Optimizer& optimizer,
    const torch::Tensor& token_ids, const torch::Tensor& labels,
    const torch::Tensor& key_padding_mask = {});

double train_epoch(slm::Bert &model, torch::optim::Optimizer& optimizer,
    const DataSource& data_source, int64_t batch_cnt);

double eval(slm::Bert &model, 
    const torch::Tensor &validation_ids, const torch::Tensor &labels);

}
