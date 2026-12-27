#pragma once

#include "tokenizer/bpe.h"
#include "tokenizer/word_level.h"
#include "training/config.h"

#include <torch/types.h>

#include <cstdint>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace slm {

struct PhraseBankExample {
    std::vector<bpe::TokenId> token_ids;
    std::int64_t label;
};

struct PhraseBankBatch {
    torch::Tensor token_ids;
    torch::Tensor key_padding_mask;
    torch::Tensor labels;
};

using AnyTokenizer = std::variant<bpe::Tokenizer, word_level::Tokenizer>;

AnyTokenizer load_tokenizer(TokenizerType type, const std::string& path);
std::int32_t tokenizer_vocab_size(const AnyTokenizer& tokenizer);

// max_seq_len includes [CLS]. Longer sentences are truncated from the right.
std::vector<PhraseBankExample> load_phrasebank(
    const std::string& path, const bpe::Tokenizer& tokenizer, std::size_t max_seq_len);

std::vector<PhraseBankExample> load_phrasebank(
    const std::string& path, const word_level::Tokenizer& tokenizer, std::size_t max_seq_len);

std::vector<PhraseBankExample> load_phrasebank(
    const std::string& path, const AnyTokenizer& tokenizer, std::size_t max_seq_len);

PhraseBankBatch make_phrasebank_batch(std::span<const PhraseBankExample> examples);

}  // namespace slm
