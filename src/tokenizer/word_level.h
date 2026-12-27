#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slm {
namespace word_level {

using TokenId = std::int32_t;

enum class SpecialToken : TokenId {
    CLS = 0,
    UNK = 1,
    PAD = 2
};

class Tokenizer {
public:
    Tokenizer();

    // Builds vocabulary from whitespace-separated, ASCII-lowercased words.
    // Total budget includes CLS (0), UNK (1), and PAD (2); budgets below 3 are invalid.
    void train(const std::string& corpus, std::int32_t vocab_budget);

    // Maps whitespace-separated, ASCII-lowercased words to IDs (OOV -> UNK=1).
    // Leaves special tokens ([CLS], [PAD]) to the caller.
    std::vector<TokenId> encode(std::string_view raw_str) const;

    // Maps token IDs back to space-separated tokens. Throws std::out_of_range on invalid IDs.
    std::string decode(const std::vector<TokenId>& tids) const;

    // Total vocabulary size including the 3 special tokens.
    std::int32_t vocab_size() const;

    void save(const std::string& file_path) const;

    void load(const std::string& file_path);

private:
    static constexpr TokenId kBaseSize = 3;
    std::unordered_map<std::string, TokenId> word_to_id_;
    std::vector<std::string> id_to_word_;  // index 0 -> ID 3
};

}  // namespace word_level
}  // namespace slm
