#pragma once

#include <ATen/core/interned_strings.h>
#include <torch/nn/modules/container/modulelist.h>
#include <torch/nn/pimpl.h>
#include <torch/torch.h>

#include "bert/tokenizer/token_embedding.h"
#include "bert/positional/positional_encoding.h"
#include "bert/classifier/classifier_head.h"

namespace slm {

class BertImpl : public torch::nn::Module {
public: 
    BertImpl(
        int64_t vocab_size, int64_t max_seq_len, int64_t d_model, 
        int64_t num_heads, int64_t d_ff, int64_t num_layers, int64_t num_classes
    ); // 7 hyperparameters --- SIUUUUUU (Messi fan btw)

    // [B, seq_len] + [B, seq_len] -> [B, num_classes]
    torch::Tensor forward(const torch::Tensor& token_ids, const torch::Tensor& key_padding_mask = {});

    // trainable stuffs
    TokenEmbedding token_embedding{nullptr};
    PositionalEncoding positional_embedding{nullptr};
    torch::nn::ModuleList encoder_layers{nullptr};
    ClassifierHead classifier{nullptr};
};
TORCH_MODULE(Bert);

}