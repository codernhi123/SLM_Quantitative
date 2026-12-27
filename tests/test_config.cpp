#include "training/config.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace slm;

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

TrainConfig parse_vec(std::vector<std::string> args, bool& show_help) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& s : args) argv.push_back(s.data());
    return parse_train_args(static_cast<int>(argv.size()), argv.data(), show_help);
}

void test_defaults() {
    bool help = false;
    auto cfg = parse_vec({"train_phrasebank"}, help);
    expect(!help, "help should be false");
    expect(cfg.tokenizer == TokenizerType::BPE, "default tokenizer should be BPE");
    expect(cfg.tokenizer_path == "data/tokenizer/tokenizer_trained_state.txt", "wrong default BPE path");
    expect(cfg.checkpoint_path == "data/checkpoints/phrasebank_b.pt", "wrong default BPE checkpoint");
    expect(cfg.max_seq_len == 128 && cfg.d_model == 64 && cfg.num_heads == 4, "wrong default model dims");
    expect(cfg.batch_size == 32 && cfg.epochs == 10 && cfg.seed == 42, "wrong default training args");
}

void test_cli_word_level_defaults() {
    bool help = false;
    auto cfg = parse_vec({"train_phrasebank", "--tokenizer", "word_level"}, help);
    expect(cfg.tokenizer == TokenizerType::WordLevel, "expected WordLevel");
    expect(cfg.tokenizer_path == "data/tokenizer/word_level_vocab.txt", "wrong default word_level path");
    expect(cfg.checkpoint_path == "data/checkpoints/phrasebank_a.pt", "wrong default word_level checkpoint");

    auto alias = parse_vec({"train_phrasebank", "--tokenizer", "word"}, help);
    expect(alias.tokenizer == TokenizerType::WordLevel, "expected 'word' alias to map to WordLevel");
}

void test_config_file_and_cli_override() {
    namespace fs = std::filesystem;
    const auto suffix = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto dir = fs::temp_directory_path() / ("slm-config-" + suffix);
    expect(fs::create_directory(dir), "could not create temp dir");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ignored;
            fs::remove_all(path, ignored);
        }
    } cleanup{dir};

    const auto cfg_path = (dir / "test.cfg").string();
    {
        std::ofstream out(cfg_path);
        out << "# sample config\n"
            << "name = Custom Run\n"
            << "tokenizer = word_level\n"
            << "d_model = 32\n"
            << "num_heads = 2\n"
            << "epochs = 5\n"
            << "lr = 0.0025\n"
            << "seed = 99\n"
            << "init_checkpoint = data/checkpoints/base.pt\n";
    }

    bool help = false;
    auto cfg = parse_vec({"train_phrasebank", "--config", cfg_path,
                          "--tokenizer", "bpe", "--epochs", "2"}, help);
    expect(cfg.name == "Custom Run", "config name lost");
    expect(cfg.tokenizer == TokenizerType::BPE, "CLI should override tokenizer");
    expect(cfg.tokenizer_path == "data/tokenizer/tokenizer_trained_state.txt",
           "unset tokenizer_path should follow final tokenizer");
    expect(cfg.checkpoint_path == "data/checkpoints/phrasebank_b.pt",
           "unset checkpoint_path should follow final tokenizer");
    expect(cfg.init_checkpoint_path == "data/checkpoints/base.pt", "init_checkpoint mismatch");
    expect(cfg.d_model == 32 && cfg.num_heads == 2, "model overrides mismatch");
    expect(cfg.epochs == 2, "CLI should override epochs");
    expect(std::abs(cfg.lr - 0.0025) < 1e-12, "lr mismatch");
    expect(cfg.seed == 99, "seed mismatch");
}

void test_explicit_paths_preserved() {
    bool help = false;
    auto cfg = parse_vec({"train_phrasebank",
                          "--tokenizer", "word_level",
                          "--tokenizer-path", "custom/tok.txt",
                          "--checkpoint", "custom/out.pt"}, help);
    expect(cfg.tokenizer_path == "custom/tok.txt", "explicit tokenizer_path overwritten");
    expect(cfg.checkpoint_path == "custom/out.pt", "explicit checkpoint_path overwritten");
}

void test_help_and_errors() {
    bool help = false;
    (void)parse_vec({"train_phrasebank", "--help"}, help);
    expect(help, "--help should set show_help");

    expect_throw<std::invalid_argument>([&] {
        (void)parse_vec({"train_phrasebank", "--unknown"}, help);
    });
    expect_throw<std::invalid_argument>([&] {
        (void)parse_vec({"train_phrasebank", "--tokenizer"}, help);
    });
    expect_throw<std::invalid_argument>([&] {
        (void)parse_vec({"train_phrasebank", "--tokenizer", "char"}, help);
    });
    expect_throw<std::invalid_argument>([&] {
        (void)parse_vec({"train_phrasebank", "--epochs", "0"}, help);
    });
    expect_throw<std::invalid_argument>([&] {
        (void)parse_vec({"train_phrasebank", "--batch-size", "0"}, help);
    });
    expect_throw<std::invalid_argument>([&] {
        (void)parse_vec({"train_phrasebank", "--d-model", "65", "--num-heads", "4"}, help);
    });
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"default config", test_defaults},
        {"CLI word_level defaults", test_cli_word_level_defaults},
        {"config file and CLI override", test_config_file_and_cli_override},
        {"explicit paths preserved", test_explicit_paths_preserved},
        {"help flag and validation errors", test_help_and_errors},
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
