#pragma once 

#include <bits/stdc++.h>
#include <compare>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace slm {
namespace bpe {

const int32_t ARR_SIZE = 500000;
using tpair = std::pair<std::pair<int32_t, int32_t>, int32_t>; //{{letter1, letter2}, lazy ahh freq}

struct Node {
    int32_t token_id; //start as ascii char -> grows to ARR_SIZE
    int32_t prev = -1;
    int32_t next = -1;
};

struct PairHash {
    template <typename T1, typename T2>
    std::size_t operator()(const std::pair<T1, T2>& p) const noexcept {
        std::size_t h1 = std::hash<T1>{}(p.first);
        std::size_t h2 = std::hash<T2>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

class LList { // each store a letter (made in array for maximizing performance)
public:
    LList() {
        size = 0;
        arr[head].next = tail;
        arr[head].prev = -1;
        arr[tail].next = -1;
        arr[tail].prev = head;
    }
    void insert(int32_t tid) {
    // insert to last spot only
        if (size+1 + 1 == ARR_SIZE) {
            throw std::out_of_range("Insertion exceeds boundary");
        }
        size++;
        auto cur = size + 1;
        arr[cur].prev = arr[tail].prev;
        arr[cur].next = tail;
        arr[arr[tail].prev].next = cur;
        arr[tail].prev = cur;
        arr[cur].token_id = tid;
    }
    void merge(int32_t idx, int32_t new_token_id) {
    // merge idx to idx + 1
        if (idx >= size+2 || idx < 0) { 
            //stupid segfault
            throw std::invalid_argument("out-of-bounds merging");
        }
        if (idx == head || idx == tail || arr[idx].next == tail) {
            //stupid but not segfault, gotta catch by us
            throw std::invalid_argument("out-of-bounds merging");
        }
        if (arr[idx].prev == -1 && arr[idx].next == -1) {
            //simply stale data left by lazy propagation.
            return;
        }
        arr[arr[arr[idx].next].next].prev = idx;
        auto dead = arr[idx].next;
        arr[idx].next = arr[arr[idx].next].next;
        arr[idx].token_id = new_token_id;
        //below marks as dead
        arr[dead].prev = -1; 
        arr[dead].next = -1; 
    }
    int32_t size = 0; // reflect the size after all inserts (should happen before merging -- which we dont touch ? :v)
    std::vector<Node> arr{ARR_SIZE};
    int32_t head = 0;
    int32_t tail = 1;
};

struct TrainState {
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
    std::unordered_map<std::pair<int32_t, int32_t>, std::vector<int32_t>, PairHash> occur_hmap;
    std::unordered_map<std::pair<int32_t, int32_t>, int32_t, PairHash> freq_hmap;
};

enum class SpecialToken : uint32_t {
    CLS = 0,
    UNK = 1, // for word level experiment, useless for BPE subword 
    PAD = 2
};

class Tokenizer {
public:
    Tokenizer();

    // One sentence per line. The total budget includes special IDs and all bytes.
    // A new training run replaces previous rules. Budgets below 259 are invalid.
    void train(const std::string& corpus, int32_t vocab_size);
    
    // Raw bytes use IDs 3..258. Learned IDs start at 259 in merge order.
    // Encoding preserves the input bytes and leaves special tokens to the caller.
    std::vector<int32_t> encode(std::string_view raw_str) const;

    // Actual number of IDs, including the 259 available before training.
    int32_t vocab_size() const;

    void save(std::string file_path) const;

    void load(std::string file_path);

    std::string decode(const std::vector<int32_t>& tids) const;

private:
    friend struct TokenizerTestAccess;
    int32_t vocab_budget = 1u << 11; // 3 special IDs, 256 bytes, up to 1,789 merges
    std::unordered_map<std::pair<int32_t, int32_t>, int32_t, PairHash> merge_table;
};

}
}
