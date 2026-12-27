#include "tokenizer/word_level.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace slm::word_level;
using IDs = std::vector<TokenId>;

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

void test_special_ids_and_base_size() {
    expect(static_cast<int>(SpecialToken::CLS) == 0 &&
           static_cast<int>(SpecialToken::UNK) == 1 &&
           static_cast<int>(SpecialToken::PAD) == 2, "expected CLS=0, UNK=1, PAD=2");
    Tokenizer tokenizer;
    expect(tokenizer.vocab_size() == 3, "fresh vocabulary should have 3 special IDs");
}

void test_budget_validation() {
    Tokenizer tokenizer;
    expect_throw<std::invalid_argument>([&] { tokenizer.train("profit rose", 2); });
    expect_throw<std::invalid_argument>([&] { tokenizer.train("profit rose", 0); });
    tokenizer.train("profit rose", 3);
    expect(tokenizer.vocab_size() == 3, "budget 3 should learn 0 words");
    expect(tokenizer.encode("profit rose") == IDs{1, 1}, "all words should map to UNK");
}

void test_frequency_and_tie_breaking() {
    Tokenizer tokenizer;
    // Frequencies: rose=3, beta=2, alpha=2, fell=1
    tokenizer.train("rose beta rose alpha fell beta alpha rose", 6);
    expect(tokenizer.vocab_size() == 6, "expected 3 special + 3 learned words");
    // Expected order: rose (3), alpha (2), beta (2); fell dropped.
    expect(tokenizer.encode("rose alpha beta fell") == IDs{3, 4, 5, 1},
           "wrong frequency or lexicographical tie ordering");
}

void test_lowercasing_and_whitespace() {
    Tokenizer tokenizer;
    tokenizer.train("Profit\tROSE\n  profit\r\nFell ", 10);
    expect(tokenizer.vocab_size() == 6, "expected 3 unique lowercased words");
    expect(tokenizer.encode("") == IDs{}, "empty input should encode empty");
    expect(tokenizer.encode("   \t\n  ") == IDs{}, "whitespace-only input should encode empty");
    expect(tokenizer.encode("  PROFIT\trose\nFELL  ") == IDs{3, 5, 4},
           "wrong lowercasing or whitespace splitting");
}

void test_oov_and_retraining() {
    Tokenizer tokenizer;
    tokenizer.train("gain gain loss", 5);
    expect(tokenizer.encode("gain loss unknown") == IDs{3, 4, 1}, "wrong OOV handling");
    tokenizer.train("up up down", 4);
    expect(tokenizer.vocab_size() == 4, "retraining did not reset vocabulary size");
    expect(tokenizer.encode("up gain down") == IDs{3, 1, 1}, "retraining kept old words");
}

void test_decode() {
    Tokenizer tokenizer;
    tokenizer.train("profit profit rose", 5);
    expect(tokenizer.decode({}) == "", "empty decode should be empty string");
    expect(tokenizer.decode({0, 3, 4, 1, 2}) == "[CLS] profit rose [UNK] [PAD]",
           "wrong decode output");
    expect_throw<std::out_of_range>([&] { (void)tokenizer.decode({-1}); });
    expect_throw<std::out_of_range>([&] { (void)tokenizer.decode({5}); });
}

void test_save_and_load() {
    namespace fs = std::filesystem;
    const auto suffix = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto dir = fs::temp_directory_path() / ("slm-word-level-" + suffix);
    expect(fs::create_directory(dir), "could not create temporary directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } cleanup{dir};

    const auto path = (dir / "vocab.txt").string();
    Tokenizer original, restored;
    original.train("profit profit rose euro", 6);
    original.save(path);
    expect(fs::is_regular_file(path), "missing saved vocabulary file");
    restored.load(path);
    expect(restored.vocab_size() == original.vocab_size(), "wrong vocab size after load");
    expect(restored.encode("Profit euro rose missing") == IDs{3, 4, 5, 1},
           "wrong encoding after load");
    expect(restored.decode({3, 4, 5, 1}) == "profit euro rose [UNK]",
           "wrong decoding after load");

    // Reject duplicate token file.
    const auto dup_path = (dir / "dup.txt").string();
    {
        std::ofstream out(dup_path);
        out << "2\nprofit\nprofit\n";
    }
    expect_throw<std::runtime_error>([&] { restored.load(dup_path); });

    // Reject whitespace inside token.
    const auto ws_path = (dir / "ws.txt").string();
    {
        std::ofstream out(ws_path);
        out << "1\nnet sales\n";
    }
    expect_throw<std::runtime_error>([&] { restored.load(ws_path); });

    // Reject trailing unexpected data.
    const auto extra_path = (dir / "extra.txt").string();
    {
        std::ofstream out(extra_path);
        out << "1\nprofit\nextra\n";
    }
    expect_throw<std::runtime_error>([&] { restored.load(extra_path); });

    // Failed loads must preserve previously loaded state.
    expect(restored.vocab_size() == 6 && restored.encode("profit") == IDs{3},
           "failed load mutated existing tokenizer state");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"special IDs and initial size", test_special_ids_and_base_size},
        {"budget validation", test_budget_validation},
        {"frequency and tie breaking", test_frequency_and_tie_breaking},
        {"lowercasing and whitespace", test_lowercasing_and_whitespace},
        {"OOV and retraining", test_oov_and_retraining},
        {"decode and bounds", test_decode},
        {"save, load, and validation", test_save_and_load},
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
