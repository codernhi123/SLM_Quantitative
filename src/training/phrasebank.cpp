#include "training/phrasebank.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace slm {

namespace {

template <typename EncodeFn>
std::vector<PhraseBankExample> load_phrasebank_with(
    const std::string& path, std::size_t max_seq_len, EncodeFn&& encode_fn) {
    if (max_seq_len < 2) {
        throw std::invalid_argument("max_seq_len must allow [CLS] and at least one text token");
    }

    std::ifstream input(path);
    std::string line;
    if (!std::getline(input, line) || line != "label\tsentence") {
        throw std::runtime_error("Could not read PhraseBank TSV header in " + path);
    }

    std::vector<PhraseBankExample> examples;
    while (std::getline(input, line)) {
        if (line.size() < 3 || line[0] < '0' || line[0] > '2' || line[1] != '\t') {
            throw std::runtime_error("Invalid PhraseBank row in " + path + " at line " +
                                     std::to_string(examples.size() + 2));
        }
        auto token_ids = encode_fn(std::string_view(line).substr(2));
        token_ids.resize(std::min(token_ids.size(), max_seq_len - 1));
        token_ids.insert(token_ids.begin(), static_cast<bpe::TokenId>(bpe::SpecialToken::CLS));
        examples.push_back({std::move(token_ids), line[0] - '0'});
    }
    if (input.bad() || examples.empty()) {
        throw std::runtime_error("Could not read PhraseBank examples from " + path);
    }
    return examples;
}

}  // namespace

std::vector<PhraseBankExample> load_phrasebank(
    const std::string& path, const bpe::Tokenizer& tokenizer, std::size_t max_seq_len) {
    return load_phrasebank_with(path, max_seq_len, [&](std::string_view sentence) {
        return tokenizer.encode(sentence);
    });
}

AnyTokenizer load_tokenizer(TokenizerType type, const std::string& path) {
    if (type == TokenizerType::WordLevel) {
        word_level::Tokenizer tokenizer;
        tokenizer.load(path);
        return tokenizer;
    }
    bpe::Tokenizer tokenizer;
    tokenizer.load(path);
    return tokenizer;
}

std::int32_t tokenizer_vocab_size(const AnyTokenizer& tokenizer) {
    return std::visit([](const auto& tok) { return tok.vocab_size(); }, tokenizer);
}

std::vector<PhraseBankExample> load_phrasebank(
    const std::string& path, const word_level::Tokenizer& tokenizer, std::size_t max_seq_len) {
    static_assert(static_cast<int>(word_level::SpecialToken::CLS) == static_cast<int>(bpe::SpecialToken::CLS));
    static_assert(static_cast<int>(word_level::SpecialToken::UNK) == static_cast<int>(bpe::SpecialToken::UNK));
    static_assert(static_cast<int>(word_level::SpecialToken::PAD) == static_cast<int>(bpe::SpecialToken::PAD));
    return load_phrasebank_with(path, max_seq_len, [&](std::string_view sentence) {
        return tokenizer.encode(sentence);
    });
}

std::vector<PhraseBankExample> load_phrasebank(
    const std::string& path, const AnyTokenizer& tokenizer, std::size_t max_seq_len) {
    return std::visit([&](const auto& tok) {
        return load_phrasebank(path, tok, max_seq_len);
    }, tokenizer);
}

PhraseBankBatch make_phrasebank_batch(std::span<const PhraseBankExample> examples) {
    if (examples.empty()) {
        throw std::invalid_argument("Cannot batch zero PhraseBank examples");
    }
    std::size_t longest = 0;
    for (const auto& example : examples) {
        longest = std::max(longest, example.token_ids.size());
    }
    const auto batch_size = static_cast<std::int64_t>(examples.size());
    const auto seq_len = static_cast<std::int64_t>(longest);
    PhraseBankBatch batch{
        torch::full({batch_size, seq_len}, static_cast<std::int64_t>(bpe::SpecialToken::PAD), torch::kInt64),
        torch::ones({batch_size, seq_len}, torch::kBool),
        torch::empty({batch_size}, torch::kInt64)
    };
    auto ids = batch.token_ids.accessor<std::int64_t, 2>();
    auto mask = batch.key_padding_mask.accessor<bool, 2>();
    auto labels = batch.labels.accessor<std::int64_t, 1>();
    for (std::int64_t row = 0; row < batch_size; ++row) {
        const auto& example = examples[static_cast<std::size_t>(row)];
        labels[row] = example.label;
        std::int64_t col = 0;
        for (const auto id : example.token_ids) {
            ids[row][col] = id;
            mask[row][col] = false;
            ++col;
        }
    }
    return batch;
}

}  // namespace slm
