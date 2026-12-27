#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace slm {

enum class TokenizerType {
    BPE,
    WordLevel,
};

TokenizerType parse_tokenizer_type(std::string_view value);
std::string_view to_string(TokenizerType type);

struct TrainConfig {
    std::string name;
    TokenizerType tokenizer = TokenizerType::BPE;
    std::string tokenizer_path;
    std::string train_path = "data/phrasebank/train.tsv";
    std::string val_path = "data/phrasebank/validation.tsv";
    std::string checkpoint_path;
    std::string init_checkpoint_path;

    std::int64_t max_seq_len = 128;
    std::int64_t d_model = 64;
    std::int64_t num_heads = 4;
    std::int64_t d_ff = 256;
    std::int64_t num_layers = 2;
    std::int64_t num_classes = 3;

    std::size_t batch_size = 32;
    int epochs = 10;
    double lr = 1e-3;
    int seed = 42;
    int num_threads = 2;
};

// Loads key = value pairs into config. Supports # comments and blank lines.
void load_config_file(const std::string& path, TrainConfig& config);

// Loads --config <path> first if present, applies CLI flags on top, validates,
// and fills default tokenizer_path, checkpoint_path, and name when unset.
TrainConfig parse_train_args(int argc, char** argv, bool& show_help);

std::string train_usage(std::string_view program_name);

}  // namespace slm
