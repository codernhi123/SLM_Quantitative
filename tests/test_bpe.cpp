#include "tokenizer/bpe.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slm::bpe {

// Inspect training independently of encode(), without exposing mutable state.
struct TokenizerTestAccess {
    static const auto& rules(const Tokenizer& tokenizer) {
        return tokenizer.merge_table;
    }
};

}  // namespace slm::bpe

namespace {

using namespace slm::bpe;
using Pair = std::pair<int32_t, int32_t>;
using IDs = std::vector<int32_t>;
constexpr int32_t base_size = 259;

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Error, typename Action>
void expect_throw(Action action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception was missing");
}

void check_list(const LList& list, const IDs& expected) {
    int32_t current = list.head;
    for (auto id : expected) {
        const auto next = list.arr.at(current).next;
        expect(next != list.tail, "list ended early");
        const auto& node = list.arr.at(next);
        expect(node.prev == current && node.token_id == id, "wrong link or token");
        current = next;
    }
    expect(list.arr.at(current).next == list.tail && list.arr.at(list.tail).prev == current,
           "wrong final links");
}

void test_insert() {
    LList list;
    check_list(list, {});
    IDs expected;
    for (int id = 3; id <= 258; ++id) {
        list.insert(id);
        expected.push_back(id);
    }
    check_list(list, expected);
}

void test_capacity() {
    LList list;
    for (int i = 0; i < ARR_SIZE - 2; ++i) list.insert(3);
    expect_throw<std::out_of_range>([&] { list.insert(4); });
    expect(list.size == ARR_SIZE - 2, "failed insertion changed size");
}

void test_merge() {
    LList list;
    for (int id : {68, 69, 70, 71}) list.insert(id);
    list.merge(3, 259);
    check_list(list, {68, 259, 71});
    expect(list.arr[4].prev == -1 && list.arr[4].next == -1, "consumed node still linked");
    list.merge(4, 260);
    check_list(list, {68, 259, 71});
    list.merge(3, 260);
    check_list(list, {68, 260});
    list.merge(2, 261);
    check_list(list, {261});
}

void test_bounds() {
    LList list;
    list.insert(68);
    list.insert(69);
    for (int idx : {-1, 0, 1, 3, 4, ARR_SIZE}) {
        expect_throw<std::invalid_argument>([&] { list.merge(idx, 259); });
        check_list(list, {68, 69});
    }
}

void test_heap() {
    TrainState state;
    for (tpair entry : std::vector<tpair>{{{2, 1}, 5}, {{1, 3}, 5}, {{1, 2}, 5}, {{9, 9}, 6}})
        state.heap.push(entry);
    for (Pair pair : std::vector<Pair>{{9, 9}, {1, 2}, {1, 3}, {2, 1}}) {
        expect(state.heap.top().first == pair, "wrong frequency or tie ordering");
        state.heap.pop();
    }
}

void test_special_ids() {
    expect(static_cast<int>(SpecialToken::CLS) == 0 &&
           static_cast<int>(SpecialToken::UNK) == 1 &&
           static_cast<int>(SpecialToken::PAD) == 2, "expected CLS=0, UNK=1, PAD=2");
}

void check_rules(const Tokenizer& tokenizer, const std::vector<Pair>& expected) {
    const auto& rules = TokenizerTestAccess::rules(tokenizer);
    expect(rules.size() == expected.size(), "expected " + std::to_string(expected.size()) +
           " rules, got " + std::to_string(rules.size()));
    int32_t id = base_size;
    for (const auto& pair : expected) {
        expect(rules.contains(pair) && rules.at(pair) == id,
               "wrong merge for token ID " + std::to_string(id));
        ++id;
    }
}

void test_base_size() {
    Tokenizer tokenizer;
    expect(tokenizer.vocab_size() == base_size, "fresh vocabulary should have 259 IDs");
}

void test_budget() {
    Tokenizer tokenizer;
    expect_throw<std::invalid_argument>([&] { tokenizer.train("ab", 258); });
    tokenizer.train("ab", 259);
    check_rules(tokenizer, {});
}

void test_no_pairs() {
    Tokenizer tokenizer;
    for (const auto& corpus : {"", "a", "a\n\nb"}) {
        tokenizer.train(corpus, 2048);
        check_rules(tokenizer, {});
    }
}

void test_one_merge() {
    Tokenizer tokenizer;
    tokenizer.train("aaaaabcbcbc", 260);
    check_rules(tokenizer, {{100, 100}});
}

void test_sentences() {
    Tokenizer tokenizer;
    tokenizer.train("ab\ncd", 2048);
    check_rules(tokenizer, {{100, 101}, {102, 103}});
    expect(tokenizer.vocab_size() == 261, "actual size should be 261");
}

void test_stale_counts() {
    Tokenizer tokenizer;
    tokenizer.train("abcd\nabcd\nbc\nbc", 262);
    check_rules(tokenizer, {{101, 102}, {100, 259}, {260, 103}});
}

void test_repeated_pairs() {
    Tokenizer tokenizer;
    tokenizer.train("aaaaaaaaaa", 263);
    check_rules(tokenizer, {{100, 100}, {259, 259}, {260, 259}, {260, 261}});
}

void test_retraining() {
    Tokenizer tokenizer;
    tokenizer.train("abababab", 262);
    auto first = TokenizerTestAccess::rules(tokenizer);
    tokenizer.train("cd", 260);
    check_rules(tokenizer, {{102, 103}});
    tokenizer.train("abababab", 262);
    check_rules(tokenizer, {{100, 101}, {259, 259}, {260, 260}});
    expect(TokenizerTestAccess::rules(tokenizer) == first, "retraining changed merge order");
}

void test_bytes() {
    Tokenizer tokenizer;
    std::string bytes;
    IDs expected;
    for (int i = 0; i < 256; ++i) {
        bytes.push_back(static_cast<char>(i));
        expected.push_back(i + 3);
    }
    expect(tokenizer.encode("").empty(), "empty input produced tokens");
    expect(tokenizer.encode(bytes) == expected, "incorrect byte IDs including NUL or high bytes");
}

void test_rank() {
    Tokenizer tokenizer;
    tokenizer.train("bc\nbc\nab", 261);
    expect(tokenizer.encode("abc") == IDs{100, 259}, "earlier bc rule should win");
    expect(tokenizer.encode("ab") == IDs{260}, "missing ab rule");
    expect(tokenizer.vocab_size() == 261, "encoding changed vocabulary size");
}

void test_overlap() {
    Tokenizer tokenizer;
    tokenizer.train("aaaaa", 260);
    expect(tokenizer.encode("aaaaa") == IDs{259, 259, 100}, "wrong left-to-right overlap handling");
}

void test_reference_cases() {
    // Frozen examples from an independent full-recount reference, seed 42.
    struct Example {
        std::string corpus;
        std::string input;
        std::vector<Pair> rules;
        IDs encoded;
    };
    const Example cases[] = {
        {"bcbbacabbabcba", "cbacccccca",
         {{101, 100}, {101, 102}, {101, 259}, {100, 261}, {102, 262}, {260, 259}},
         {102, 259, 102, 102, 102, 102, 102, 102, 100}},
        {"bbbbcacbaccbba", "bbcaaabccb",
         {{101, 101}, {100, 102}, {101, 260}, {102, 259}, {102, 260}, {259, 259}},
         {259, 102, 100, 100, 100, 101, 102, 102, 101}},
        {"caacbaaabcbcab", "bbaaacccca",
         {{100, 100}, {100, 101}, {102, 101}, {102, 259}, {102, 260}, {259, 260}},
         {101, 101, 259, 100, 102, 102, 102, 102, 100}},
        {"bacacaccbbccbc", "bcbbcacacb",
         {{100, 102}, {101, 102}, {259, 259}, {101, 260}, {101, 261}, {102, 260}},
         {260, 262, 261, 101}},
        {"bbcccabcaabcbb", "bbcbbacccb",
         {{101, 102}, {100, 259}, {100, 260}, {101, 101}, {101, 259}, {102, 102}},
         {263, 262, 100, 264, 102, 101}},
        {"cabcbbcbabccca", "bacaaabcaa",
         {{101, 102}, {100, 259}, {101, 259}, {101, 260}, {102, 100}, {102, 260}},
         {101, 100, 263, 100, 260, 100, 100}},
        {"babcccaaccbbcc", "accacacacc",
         {{102, 102}, {101, 259}, {100, 100}, {100, 260}, {101, 260}, {101, 262}},
         {100, 259, 100, 102, 100, 102, 100, 259}},
        {"cbcaaccaacccbc", "ccaacabcca",
         {{102, 102}, {100, 100}, {101, 102}, {102, 261}, {260, 259}, {262, 263}},
         {259, 260, 102, 100, 101, 259, 100}},
        {"baccabcaccaaac", "abaaaccaaa",
         {{100, 102}, {102, 100}, {259, 260}, {100, 259}, {101, 102}, {101, 261}},
         {100, 101, 100, 100, 261, 100, 100}},
        {"cbcccbbbabbbab", "babcabcacb",
         {{101, 101}, {101, 100}, {102, 102}, {259, 260}, {101, 261}, {102, 262}},
         {260, 101, 102, 100, 101, 102, 100, 102, 101}},
    };
    Tokenizer tokenizer;
    for (const auto& example : cases) {
        tokenizer.train(example.corpus, 265);
        check_rules(tokenizer, example.rules);
        expect(tokenizer.encode(example.input) == example.encoded,
               "reference mismatch for " + example.corpus);
    }
}

void test_round_trip() {
    Tokenizer tokenizer;
    tokenizer.train("profit rose\nprofit fell\n€5.50", 275);
    for (std::string text : {"", "profit rose", "€5.50", "未見", " [CLS]  +2%\n"}) {
        expect(tokenizer.decode(tokenizer.encode(text)) == text, "round trip changed input bytes");
    }
}

void test_reload() {
    namespace fs = std::filesystem;
    const auto suffix = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto dir = fs::temp_directory_path() / ("slm-bpe-" + suffix);
    expect(fs::create_directory(dir), "could not create temporary directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } cleanup{dir};
    const auto path = (dir / "tokenizer.bin").string();
    Tokenizer original, restored;
    original.train("bc\nbc\nab", 261);
    original.save(path);
    expect(fs::is_regular_file(path), "missing saved tokenizer");
    restored.load(path);
    check_rules(restored, {{101, 102}, {100, 101}});
    expect(restored.vocab_size() == 261, "wrong vocabulary size after load");
    expect(restored.encode("abc") == IDs{100, 259}, "wrong encoding after load");
    expect(restored.decode({100, 259}) == "abc", "wrong decoding after load");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"list insertion", test_insert},
        {"list capacity", test_capacity},
        {"list merges and stale nodes", test_merge},
        {"invalid merge indices", test_bounds},
        {"heap priority and ties", test_heap},
        {"special IDs", test_special_ids},
        {"initial vocabulary size", test_base_size},
        {"minimum budget", test_budget},
        {"no mergeable pairs", test_no_pairs},
        {"one round with overlapping counts", test_one_merge},
        {"sentence boundaries and early stop", test_sentences},
        {"stale counts and changed neighbors", test_stale_counts},
        {"repeated pairs across rounds", test_repeated_pairs},
        {"retraining and determinism", test_retraining},
        {"all 256 byte IDs", test_bytes},
        {"merge rank at inference", test_rank},
        {"left-to-right encoding", test_overlap},
        {"randomized reference cases", test_reference_cases},
        {"UTF-8 round trip", test_round_trip},
        {"save and reload", test_reload},
    };
    int failed = 0;
    for (const auto& [name, run] : tests) {
        try {
            run();
            std::cout << "[PASS] " << name << '\n';
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << name << ": " << e.what() << '\n';
        }
    }
    std::cout << tests.size() - failed << "/" << tests.size() << " passed\n";
    return failed == 0 ? 0 : 1;
}
