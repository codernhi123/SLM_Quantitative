#include "bert/bert.h"
#include "bert/classifier/classifier_head.h"
#include "bert/encoder/encoder_block.h"
#include "bert/positional/positional_encoding.h"
#include "bert/tokenizer/token_embedding.h"
#include <c10/core/TensorImpl.h>
#include <torch/nn/modules/container/modulelist.h>

namespace slm {

BertImpl::BertImpl(
    int64_t vocab_size, int64_t max_seq_len, int64_t d_model, 
    int64_t num_heads, int64_t d_ff, int64_t num_layers, int64_t num_classes
) 
{
    token_embedding = register_module("token_embedding", TokenEmbedding(vocab_size, d_model));
    positional_embedding = register_module("positional_embedding", PositionalEncoding(max_seq_len, d_model));
    encoder_layers = register_module("encoder_layers", torch::nn::ModuleList());
    for (int64_t i = 0; i<num_layers; i++) {
        encoder_layers->push_back(EncoderBlock(d_model, num_heads, d_ff));
    }
    classifier = register_module("classifier", ClassifierHead(d_model, num_classes));
}

torch::Tensor BertImpl::forward(const torch::Tensor& token_ids, const torch::Tensor& key_padding_mask) {
    torch::Tensor output = token_embedding->forward(token_ids);
    output = positional_embedding->forward(output);
    for (const auto& layer : *encoder_layers) {
        output = layer->as<EncoderBlockImpl>()->forward(output, key_padding_mask).output;
    }
    torch::Tensor cls_output = slm::cls_pool(output);
    auto res = classifier->forward(cls_output);
    return res;
}

}