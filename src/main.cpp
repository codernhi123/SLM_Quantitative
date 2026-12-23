/*
 * Toy task training workflow
 *
 * main.cpp
 * ├── Initialize BERT
 * ├── Initialize Adam
 * └── Training loop
 *     ├── Request a batch from the toy generator
 *     ├── Run the forward pass
 *     ├── Compute cross-entropy loss
 *     ├── Backpropagate gradients
 *     └── Update weights with Adam
 */

#include <iostream>
#include <torch/optim/adam.h>
#include"training/adam.h"
#include "training/toygen/data_generator.h"
#include "bert/bert.h"
#include "training/train.h"
#include <functional>

namespace slm {

struct BertConfig {
    int64_t vocab_size = 32;
    int64_t max_seq_len = 16;
    int64_t d_model = 64;
    int64_t num_heads = 4;
    int64_t d_ff = 256;
    int64_t num_layers = 2;
    int64_t num_classes = 2;
};

}

int main() {
    //torch::manual_seed(42);
    slm::BertConfig config;
    slm::Bert model(config.vocab_size, config.max_seq_len,
                    config.d_model, config.num_heads, config.d_ff,
                    config.num_layers, config.num_classes);
    torch::optim::AdamOptions options(0.001);
    options.betas({0.9, 0.999});
    options.eps(1e-8);
    slm::Adam Adam(model->parameters(), options);
    int64_t epoch_cnt = 20, batch_cnt = 100;
    std::mt19937 rng(6767); //saubay
    double exp_loss = 0;
    for (int i = 1; i <= epoch_cnt; i++) {
        auto data_src = [&rng, &config]() {
            return slm::token_ids_gen(128, config.max_seq_len, config.vocab_size, rng);
        };
        exp_loss = slm::train_epoch(model, Adam, data_src, batch_cnt);
        std::cout<<"-> step loss is: "<<exp_loss<<std::endl;
    }
    auto [eval_token_ids, eval_label] = slm::token_ids_gen(2048, config.max_seq_len, config.vocab_size, rng);
    double eval_val = slm::eval(model, eval_token_ids, eval_label);
    std::cout<<"=> Evaluation's accuracy is : "<<eval_val<<std::endl;
    return 0;
}
