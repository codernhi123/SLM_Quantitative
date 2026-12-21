#include "training/toygen/data_generator.h"

#include <bits/stdc++.h>
#include <complex.h>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <torch/types.h>

namespace slm {

std::pair<torch::Tensor, torch::Tensor> token_ids_gen(
    int64_t batch_size, int64_t seq_len, int64_t vocab_size, std::mt19937& rng) {
    
    if (batch_size < 1) {
        throw std::invalid_argument("Empty or invalid batch");
    }
    if (seq_len < 3) {
        throw std::invalid_argument("Insufficient space for [CLS], first token and its potential repetition");
    }
    if (vocab_size < 3) {
        throw std::invalid_argument("Insufficient distinct tokens to construct a negative example");
    }
    
    auto opts = torch::TensorOptions().dtype(torch::kInt64);
    torch::Tensor token_ids = torch::empty({batch_size, seq_len}, opts);
    torch::Tensor labels = torch::empty({batch_size}, opts);
    
    // statified sampling for labels -> construct token_ids to make life easier :v
    
    std::uniform_int_distribution<int> dist_label(0 , 1);
    std::uniform_int_distribution<int> dist_tid(1, vocab_size - 1);
    std::uniform_int_distribution<int> dist_tid_obl(2, seq_len - 1);

    int64_t* token_ids_p = token_ids.data_ptr<int64_t>();
    int64_t* labels_p = labels.data_ptr<int64_t>();
    
    for (int64_t i = 0; i < batch_size; i++) {
        int64_t label = dist_label(rng);
        labels_p[i] = label;

        token_ids_p[i * seq_len] = 0;
        auto rep = 0;
        rep = token_ids_p[i * seq_len + 1] = dist_tid(rng);

        if (label == 1) {
            for (int64_t j = 2; j < seq_len; j++) {
                auto cur = dist_tid(rng);
                token_ids_p[i * seq_len + j] = cur;
            }
            token_ids_p[i * seq_len + dist_tid_obl(rng)] = rep;
        } else {
            for (int64_t j = 2; j < seq_len; j++) {
                auto cur = dist_tid(rng);
                while (cur == rep) cur = dist_tid(rng);
                token_ids_p[i * seq_len + j] = cur;
            }
        }
    }
    return {token_ids, labels};
}

}
