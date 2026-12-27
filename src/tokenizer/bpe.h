#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <queue>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace slm {
namespace bpe {

// Both use -1 internally for separators or missing links.
using TokenId = std::int32_t;
using NodeIndex = std::int32_t;
using TokenPair = std::pair<TokenId, TokenId>;
using tpair = std::pair<TokenPair, std::int32_t>; // pair and cached frequency
inline constexpr NodeIndex ARR_SIZE = 500000;

struct Node {
    TokenId token_id = -1;
    NodeIndex prev = -1;
    NodeIndex next = -1;
};

struct PairHash {
    template <typename T1, typename T2>
    std::size_t operator()(const std::pair<T1, T2>& p) const noexcept {
        std::size_t h1 = std::hash<T1>{}(p.first);
        std::size_t h2 = std::hash<T2>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

class LList {
public:
    explicit LList(std::size_t capacity = ARR_SIZE - 2);
    void insert(TokenId tid);
    void merge(NodeIndex idx, TokenId new_token_id);

    NodeIndex next(NodeIndex idx) const { return node(idx).next; }
    NodeIndex prev(NodeIndex idx) const { return node(idx).prev; }
    TokenId value_tid(NodeIndex idx) const { return node(idx).token_id; }
    TokenPair pair_at(NodeIndex idx) const {
        return {value_tid(idx), value_tid(next(idx))};
    }
    NodeIndex prev_tail() const { return prev(tail); }
    NodeIndex next_head() const { return next(head); }
    bool is_dead(NodeIndex idx) const {
        return prev(idx) == -1 && next(idx) == -1;
    }

    NodeIndex size = 0; // Total insertions, including nodes consumed by merges.
    std::vector<Node> arr;
    NodeIndex head = 0;
    NodeIndex tail = 1;

private:
    Node& node(NodeIndex idx) { return arr.at(static_cast<std::size_t>(idx)); }
    const Node& node(NodeIndex idx) const { return arr.at(static_cast<std::size_t>(idx)); }
};

class TrainState {
public:
    LList ll;
    struct FreqCmp {
        bool operator()(const tpair& a, const tpair& b) const {
            if (a.second < b.second) return true;
            else if (a.second == b.second) {
                return a.first > b.first;
            }
            else return false;
        }
    };
    std::priority_queue<tpair, std::vector<tpair>, FreqCmp> heap;
    std::unordered_map<TokenPair, std::vector<NodeIndex>, PairHash> occur_hmap;
    std::unordered_map<TokenPair, std::int32_t, PairHash> freq_hmap;

    void apply_merge(NodeIndex idx, TokenId new_token_id, std::set<TokenPair>& s);
};

using MergeTable = std::unordered_map<TokenPair, TokenId, PairHash>;

class InferenceState {
public:
    using Candidate = std::pair<TokenId, NodeIndex>; // (merge ID, starting node index)

    InferenceState(std::size_t input_size, const MergeTable& rules);

    LList ll;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> heap;

    void enqueue_pair(NodeIndex idx);
    void apply_merge(NodeIndex idx, TokenId new_token_id);

private:
    const MergeTable& merge_table;
};

enum class SpecialToken : TokenId {
    CLS = 0,
    UNK = 1, // for word level experiment, useless for BPE subword
    PAD = 2
};

class Tokenizer {
public:
    Tokenizer();

    // 1 sentence per line. The total budget includes special IDs and all bytes.
    // 1 train() called = 1 whole training phase, budgets below 259 are invalid.
    void train(const std::string& corpus, std::int32_t vocab_budget);

    // Raw bytes use IDs 3..258 (ascii/char stuff). Learned IDs start at 259 in merge order.
    // Encoding preserves the input bytes and leaves special tokens to the caller.
    std::vector<TokenId> encode(std::string_view raw_str) const;

    // Actual number of IDs, including the 259 available before training.
    std::int32_t vocab_size() const;

    void save(const std::string& file_path) const;

    void load(const std::string& file_path);

    std::string decode(const std::vector<TokenId>& tids) const;

private:
    friend struct TokenizerTestAccess;
    std::int32_t cur_size = 256 + 3;
    std::int32_t vocab_budget_ = 1 << 11; // 3 special IDs, 256 bytes, up to 1,789 merges
    MergeTable merge_table;
};

}
}
