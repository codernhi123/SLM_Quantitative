#include "tokenizer/word_level.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace fs = std::filesystem;

namespace slm::word_level {

namespace {

bool is_ascii_space(unsigned char c) {
    return std::isspace(c) != 0;
}

char to_ascii_lower(unsigned char c) {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return static_cast<char>(c);
}

template <typename Callback>
void for_each_word(std::string_view text, Callback&& on_word) {
    std::size_t i = 0;
    std::string word;
    while (i < text.size()) {
        while (i < text.size() && is_ascii_space(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        if (i >= text.size()) break;
        word.clear();
        while (i < text.size() && !is_ascii_space(static_cast<unsigned char>(text[i]))) {
            word.push_back(to_ascii_lower(static_cast<unsigned char>(text[i])));
            ++i;
        }
        on_word(word);
    }
}

}  // namespace

Tokenizer::Tokenizer() = default;

void Tokenizer::train(const std::string& corpus, std::int32_t vocab_budget) {
    if (vocab_budget < kBaseSize) {
        throw std::invalid_argument("vocab budget cant be smaller than minimum of 3");
    }

    word_to_id_.clear();
    id_to_word_.clear();

    const auto max_words = static_cast<std::size_t>(vocab_budget - kBaseSize);
    if (max_words == 0) {
        return;
    }

    std::unordered_map<std::string, std::int64_t> counts;
    for_each_word(corpus, [&](const std::string& word) {
        ++counts[word];
    });

    std::vector<std::pair<std::string, std::int64_t>> ranked;
    ranked.reserve(counts.size());
    for (auto& entry : counts) {
        ranked.emplace_back(std::move(entry.first), entry.second);
    }

    // Descending frequency, lexicographical tie-break for determinism.
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    const auto keep = std::min(max_words, ranked.size());
    id_to_word_.reserve(keep);
    word_to_id_.reserve(keep);
    for (std::size_t i = 0; i < keep; ++i) {
        const TokenId id = kBaseSize + static_cast<TokenId>(i);
        word_to_id_.emplace(ranked[i].first, id);
        id_to_word_.push_back(std::move(ranked[i].first));
    }
}

std::vector<TokenId> Tokenizer::encode(std::string_view raw_str) const {
    std::vector<TokenId> ids;
    for_each_word(raw_str, [&](const std::string& word) {
        const auto it = word_to_id_.find(word);
        if (it != word_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            ids.push_back(static_cast<TokenId>(SpecialToken::UNK));
        }
    });
    return ids;
}

std::string Tokenizer::decode(const std::vector<TokenId>& tids) const {
    std::string out;
    for (std::size_t i = 0; i < tids.size(); ++i) {
        if (i > 0) out.push_back(' ');
        const TokenId id = tids[i];
        if (id == static_cast<TokenId>(SpecialToken::CLS)) {
            out.append("[CLS]");
        } else if (id == static_cast<TokenId>(SpecialToken::UNK)) {
            out.append("[UNK]");
        } else if (id == static_cast<TokenId>(SpecialToken::PAD)) {
            out.append("[PAD]");
        } else if (id >= kBaseSize && static_cast<std::size_t>(id - kBaseSize) < id_to_word_.size()) {
            out.append(id_to_word_[static_cast<std::size_t>(id - kBaseSize)]);
        } else {
            throw std::out_of_range("Token ID out of vocabulary range: " + std::to_string(id));
        }
    }
    return out;
}

std::int32_t Tokenizer::vocab_size() const {
    return kBaseSize + static_cast<std::int32_t>(id_to_word_.size());
}

void Tokenizer::save(const std::string& file_path) const {
    fs::path path(file_path);
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open file: " + file_path);
    }
    out << id_to_word_.size() << '\n';
    for (const auto& word : id_to_word_) {
        out << word << '\n';
    }
    out.close();
    if (!out) {
        throw std::runtime_error("Failed to write word-level tokenizer file: " + file_path);
    }
}

void Tokenizer::load(const std::string& file_path) {
    fs::path path(file_path);
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + file_path);
    }
    std::int32_t word_count = 0;
    if (!(in >> word_count) || word_count < 0 ||
        word_count > std::numeric_limits<TokenId>::max() - kBaseSize) {
        throw std::runtime_error("Invalid word-level vocabulary count");
    }

    // Consume trailing newline after count so getline starts at first word.
    std::string header_rest;
    if (!std::getline(in, header_rest)) {
        if (word_count > 0) {
            throw std::runtime_error("Unexpected end of word-level tokenizer file");
        }
    } else if (header_rest.find_first_not_of(" \t\r") != std::string::npos) {
        throw std::runtime_error("Unexpected data on word-level vocabulary header line");
    }

    std::vector<std::string> loaded_words;
    loaded_words.reserve(static_cast<std::size_t>(word_count));
    std::unordered_map<std::string, TokenId> loaded_map;
    loaded_map.reserve(static_cast<std::size_t>(word_count));
    std::unordered_set<std::string> seen;
    seen.reserve(static_cast<std::size_t>(word_count));

    for (std::int32_t i = 0; i < word_count; ++i) {
        std::string line;
        if (!std::getline(in, line)) {
            throw std::runtime_error("Unexpected end of word-level tokenizer file");
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            throw std::runtime_error("Empty token in word-level tokenizer file");
        }
        for (char c : line) {
            if (is_ascii_space(static_cast<unsigned char>(c))) {
                throw std::runtime_error("Whitespace inside token in word-level tokenizer file");
            }
        }
        if (!seen.insert(line).second) {
            throw std::runtime_error("Duplicate token in word-level tokenizer file: " + line);
        }
        const TokenId id = kBaseSize + i;
        loaded_map.emplace(line, id);
        loaded_words.push_back(std::move(line));
    }

    in >> std::ws;
    if (in.bad() || !in.eof()) {
        throw std::runtime_error("Unexpected data after word-level vocabulary entries");
    }

    word_to_id_.swap(loaded_map);
    id_to_word_.swap(loaded_words);
}

}  // namespace slm::word_level
