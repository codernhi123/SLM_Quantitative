#include "tokenizer/bpe.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <fstream>
#include <filesystem>
#include <unordered_set>

namespace fs = std::filesystem;

namespace slm::bpe {

namespace {

TokenId byte_id(char byte) {
    return static_cast<unsigned char>(byte) + 3;
}

}

LList::LList(std::size_t capacity) {
    if (capacity > std::numeric_limits<NodeIndex>::max() - 2) {
        throw std::length_error("Token sequence exceeds node index range");
    }
    arr.resize(capacity + 2);
    node(head).next = tail;
    node(tail).prev = head;
}

void LList::insert(TokenId tid) {
    if (static_cast<std::size_t>(size) >= arr.size() - 2) {
        throw std::out_of_range("Insertion exceeds boundary");
    }
    const NodeIndex cur = size + 2;
    const NodeIndex last = prev(tail);
    node(cur) = Node{tid, last, tail};
    node(last).next = cur;
    node(tail).prev = cur;
    ++size;
}

void LList::merge(NodeIndex idx, TokenId new_token_id) {
    if (idx < 0 || idx >= size + 2 || idx == head || idx == tail || next(idx) == tail) {
        throw std::invalid_argument("out-of-bounds merging");
    }
    if (is_dead(idx)) return;

    const NodeIndex dead = next(idx);
    const NodeIndex after = next(dead);
    node(after).prev = idx;
    node(idx).next = after;
    node(idx).token_id = new_token_id;
    node(dead).prev = -1;
    node(dead).next = -1;
}

void TrainState::apply_merge(NodeIndex idx, TokenId new_token_id, std::set<TokenPair>& s) {
    if (ll.prev(idx) != ll.head && ll.value_tid(ll.prev(idx)) != -1) freq_hmap[ll.pair_at(ll.prev(idx))]--;
    freq_hmap[ll.pair_at(idx)]--; // cant be tail since we ignored \n
    if (ll.next(idx) != ll.tail && ll.value_tid(ll.next(idx)) != -1 && freq_hmap[ll.pair_at(ll.next(idx))] > 0) freq_hmap[ll.pair_at(ll.next(idx))]--;
    ll.merge(idx, new_token_id);
    TokenPair new_pair = ll.pair_at(idx);
    if (ll.prev(idx) != ll.head && ll.value_tid(ll.prev(idx)) != -1) {
        freq_hmap[ll.pair_at(ll.prev(idx))]++;
        occur_hmap[ll.pair_at(ll.prev(idx))].push_back(ll.prev(idx));
        s.insert(ll.pair_at(ll.prev(idx)));
    }
    if (ll.next(idx) != ll.tail && ll.value_tid(ll.next(idx)) != -1) {
        freq_hmap[new_pair]++;
        occur_hmap[new_pair].push_back(idx);
        s.insert(new_pair);
    }
}

InferenceState::InferenceState(std::size_t input_size, const MergeTable& rules)
    : ll(input_size), merge_table(rules) {}

void InferenceState::enqueue_pair(NodeIndex idx) {
    if (idx == ll.head || ll.next(idx) == ll.tail) return;

    auto rule = merge_table.find(ll.pair_at(idx));
    if (rule != merge_table.end()) {
        heap.emplace(rule->second, idx);
    }
}

void InferenceState::apply_merge(NodeIndex idx, TokenId new_token_id) {
    // A previous merge may have consumed this node or changed its pair.
    if (ll.is_dead(idx) || ll.next(idx) == ll.tail) return;
    auto rule = merge_table.find(ll.pair_at(idx));
    if (rule == merge_table.end() || rule->second != new_token_id) return;

    ll.merge(idx, new_token_id);
    enqueue_pair(ll.prev(idx));
    enqueue_pair(idx);
}

Tokenizer::Tokenizer() = default;

void Tokenizer::train(const std::string& corpus, std::int32_t vocab_budget) {
    cur_size = 259;
    merge_table.clear();
    if (vocab_budget < cur_size) {
        throw std::invalid_argument("vocab budget cant be smaller than minimum of 259");
    }
    std::size_t i = 0;
    TokenId last_token = -1;
    TrainState state;

    //1. parse sentences into trainstate
    while (i < corpus.size()) {
        while (i < corpus.size() && corpus[i] != '\n') {
            const TokenId cur_token = byte_id(corpus[i]);
            if (last_token > 0) {
                state.freq_hmap[{last_token, cur_token}]++;
                state.occur_hmap[{last_token, cur_token}].push_back(state.ll.prev_tail());
            }
            state.ll.insert(cur_token);
            last_token = cur_token;
            i++;
        }
        if (i < corpus.size() && corpus[i] == '\n') {
        // next string
            state.ll.insert(-1); //-1 stands for seperator
            i++; last_token = -1;
            continue;
        }
    }
    //2. real merging work
    for (const auto& [pair, frequency] : state.freq_hmap) {
        state.heap.push({pair, frequency});
    }
    while (!state.heap.empty() && cur_size < vocab_budget) {
        auto mf_pair = state.heap.top();
        state.heap.pop();
        //done lazy propagate for heap
        if (state.freq_hmap[mf_pair.first] != mf_pair.second) {
            mf_pair.second = state.freq_hmap[mf_pair.first];
            if (mf_pair.second > 0) state.heap.push(mf_pair);
            continue;
        }
        // 1 merge round
        std::set<TokenPair> tmp_new_pairs;
        for (auto& pos: state.occur_hmap[mf_pair.first]) {
            if (cur_size >= vocab_budget) break;
            // check lazy stuff
            if (state.ll.is_dead(pos) == true) {
                continue;
            }
            TokenPair cur_pair = state.ll.pair_at(pos);
            if (cur_pair != mf_pair.first) {
                continue;
            }
            // merge + update hmaps + update mergetable and its ptr
            merge_table[cur_pair] = cur_size;
            state.apply_merge(pos, cur_size, tmp_new_pairs);
        }
        for (auto& new_pair: tmp_new_pairs) {
            if (state.freq_hmap[new_pair] > 0)
                state.heap.push({new_pair, state.freq_hmap[new_pair]});
        }
        cur_size++;
    }
}

std::vector<TokenId> Tokenizer::encode(std::string_view raw_str) const {
    InferenceState state(raw_str.size(), merge_table);
    for (char byte : raw_str) {
        state.ll.insert(byte_id(byte));
    }
    for (auto idx = state.ll.next_head(); idx != state.ll.tail; idx = state.ll.next(idx)) {
        state.enqueue_pair(idx);
    }

    // Lower IDs were learned earlier. Equal IDs merge left to right.
    while (!state.heap.empty()) {
        auto [merge_id, idx] = state.heap.top();
        state.heap.pop();
        state.apply_merge(idx, merge_id);
    }

    std::vector<TokenId> encoded_res;
    encoded_res.reserve(raw_str.size());
    for (auto idx = state.ll.next_head(); idx != state.ll.tail; idx = state.ll.next(idx)) {
        encoded_res.push_back(state.ll.value_tid(idx));
    }
    return encoded_res;
}

std::int32_t Tokenizer::vocab_size() const {
    return cur_size;
}

void Tokenizer::save(const std::string& file_path) const {
    fs::path path(file_path);
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open file");
    }
    out<<merge_table.size()<<'\n';
    for (const auto& [k, v]: merge_table) {
        out<<k.first<<' '<<k.second<<' '<<v<<'\n';
    }
    
    out.close();
    if (!out) {
        throw std::runtime_error("Failed to write tokenizer file");
    }
}

void Tokenizer::load(const std::string& file_path) {
    fs::path path(file_path);
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open file");
    }
    constexpr TokenId base_size = 259;
    std::int32_t rule_count = 0;
    if (!(in>>rule_count) || rule_count < 0 ||
        rule_count > std::numeric_limits<TokenId>::max() - base_size) {
        throw std::runtime_error("Invalid tokenizer rule count");
    }

    const TokenId loaded_size = base_size + rule_count;
    MergeTable loaded_rules;
    std::unordered_set<TokenId> learned_ids;
    for (std::int32_t i = 0; i < rule_count; ++i) {
        TokenPair pair;
        TokenId id = 0;
        if (!(in >> pair.first >> pair.second >> id) || id < base_size || id >= loaded_size ||
            pair.first < 3 || pair.second < 3 || pair.first >= id || pair.second >= id) {
            throw std::runtime_error("Invalid tokenizer merge rule");
        }
        if (!loaded_rules.emplace(pair, id).second || !learned_ids.insert(id).second) {
            throw std::runtime_error("Duplicate tokenizer merge pair or ID");
        }
    }
    in>>std::ws;
    if (in.bad() || !in.eof()) {
        throw std::runtime_error("Unexpected data after tokenizer merge rules");
    }

    merge_table.swap(loaded_rules);
    cur_size = loaded_size;
}

std::string Tokenizer::decode(const std::vector<TokenId>& tids) const {
    throw std::logic_error("Tokenizer::decode not implemented");
}

}
