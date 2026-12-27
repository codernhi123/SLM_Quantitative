#include "training/config.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace slm {

namespace {

std::string_view trim(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

std::int64_t parse_i64(std::string_view value, std::string_view key) {
    const std::string s(trim(value));
    if (s.empty()) {
        throw std::invalid_argument("Empty integer value for " + std::string(key));
    }
    std::size_t pos = 0;
    std::int64_t parsed = 0;
    try {
        parsed = std::stoll(s, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid integer value '" + s + "' for " + std::string(key));
    }
    if (pos != s.size()) {
        throw std::invalid_argument("Invalid integer value '" + s + "' for " + std::string(key));
    }
    return parsed;
}

double parse_double(std::string_view value, std::string_view key) {
    const std::string s(trim(value));
    if (s.empty()) {
        throw std::invalid_argument("Empty float value for " + std::string(key));
    }
    std::size_t pos = 0;
    double parsed = 0.0;
    try {
        parsed = std::stod(s, &pos);
    } catch (const std::exception&) {
        throw std::invalid_argument("Invalid float value '" + s + "' for " + std::string(key));
    }
    if (pos != s.size() || !std::isfinite(parsed)) {
        throw std::invalid_argument("Invalid float value '" + s + "' for " + std::string(key));
    }
    return parsed;
}

void apply_key_value(TrainConfig& config, std::string_view raw_key, std::string_view raw_value) {
    const std::string key = to_lower_ascii(trim(raw_key));
    const std::string_view value = trim(raw_value);
    if (value.empty()) {
        throw std::invalid_argument("Empty value for config key '" + key + "'");
    }

    if (key == "name") {
        config.name = std::string(value);
    } else if (key == "tokenizer") {
        config.tokenizer = parse_tokenizer_type(value);
    } else if (key == "tokenizer_path") {
        config.tokenizer_path = std::string(value);
    } else if (key == "train" || key == "train_path") {
        config.train_path = std::string(value);
    } else if (key == "val" || key == "val_path") {
        config.val_path = std::string(value);
    } else if (key == "checkpoint" || key == "checkpoint_path") {
        config.checkpoint_path = std::string(value);
    } else if (key == "init_checkpoint" || key == "init_checkpoint_path") {
        config.init_checkpoint_path = std::string(value);
    } else if (key == "max_seq_len") {
        config.max_seq_len = parse_i64(value, key);
    } else if (key == "d_model") {
        config.d_model = parse_i64(value, key);
    } else if (key == "num_heads") {
        config.num_heads = parse_i64(value, key);
    } else if (key == "d_ff") {
        config.d_ff = parse_i64(value, key);
    } else if (key == "num_layers") {
        config.num_layers = parse_i64(value, key);
    } else if (key == "num_classes") {
        config.num_classes = parse_i64(value, key);
    } else if (key == "batch_size") {
        const auto parsed = parse_i64(value, key);
        if (parsed <= 0) throw std::invalid_argument("batch_size must be positive");
        config.batch_size = static_cast<std::size_t>(parsed);
    } else if (key == "epochs") {
        config.epochs = static_cast<int>(parse_i64(value, key));
    } else if (key == "lr") {
        config.lr = parse_double(value, key);
    } else if (key == "seed") {
        config.seed = static_cast<int>(parse_i64(value, key));
    } else if (key == "num_threads" || key == "threads") {
        config.num_threads = static_cast<int>(parse_i64(value, key));
    } else {
        throw std::invalid_argument("Unknown config key: '" + key + "'");
    }
}

void finalize_defaults_and_validate(TrainConfig& config) {
    if (config.tokenizer_path.empty()) {
        config.tokenizer_path = (config.tokenizer == TokenizerType::WordLevel)
            ? "data/tokenizer/word_level_vocab.txt"
            : "data/tokenizer/tokenizer_trained_state.txt";
    }
    if (config.checkpoint_path.empty()) {
        config.checkpoint_path = (config.tokenizer == TokenizerType::WordLevel)
            ? "data/checkpoints/phrasebank_a.pt"
            : "data/checkpoints/phrasebank_b.pt";
    }
    if (config.name.empty()) {
        config.name = (config.tokenizer == TokenizerType::WordLevel)
            ? "Experiment A (word_level)"
            : "Experiment B (bpe)";
    }

    if (config.max_seq_len < 2) throw std::invalid_argument("max_seq_len must be >= 2");
    if (config.d_model <= 0) throw std::invalid_argument("d_model must be positive");
    if (config.num_heads <= 0) throw std::invalid_argument("num_heads must be positive");
    if (config.d_model % config.num_heads != 0) {
        throw std::invalid_argument("d_model must be divisible by num_heads");
    }
    if (config.d_ff <= 0) throw std::invalid_argument("d_ff must be positive");
    if (config.num_layers <= 0) throw std::invalid_argument("num_layers must be positive");
    if (config.num_classes < 2) throw std::invalid_argument("num_classes must be >= 2");
    if (config.batch_size == 0) throw std::invalid_argument("batch_size must be positive");
    if (config.epochs <= 0) throw std::invalid_argument("epochs must be positive");
    if (config.lr <= 0.0 || !std::isfinite(config.lr)) {
        throw std::invalid_argument("lr must be positive and finite");
    }
    if (config.num_threads <= 0) throw std::invalid_argument("threads must be positive");
}

std::string_view require_value(int argc, char** argv, int& i) {
    if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for flag '" + std::string(argv[i]) + "'");
    }
    ++i;
    return argv[i];
}

}  // namespace

TokenizerType parse_tokenizer_type(std::string_view value) {
    const std::string lower = to_lower_ascii(trim(value));
    if (lower == "bpe") {
        return TokenizerType::BPE;
    }
    if (lower == "word_level" || lower == "word-level" || lower == "word") {
        return TokenizerType::WordLevel;
    }
    throw std::invalid_argument("Unknown tokenizer type '" + std::string(value) +
                                "' (expected bpe or word_level)");
}

std::string_view to_string(TokenizerType type) {
    return type == TokenizerType::WordLevel ? "word_level" : "bpe";
}

void load_config_file(const std::string& path, TrainConfig& config) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Could not open config file: " + path);
    }
    std::string line;
    std::size_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const auto hash_pos = line.find('#');
        const std::string_view content = trim(
            hash_pos == std::string::npos ? std::string_view(line)
                                          : std::string_view(line).substr(0, hash_pos));
        if (content.empty()) continue;

        const auto eq_pos = content.find('=');
        if (eq_pos == std::string_view::npos) {
            throw std::invalid_argument("Invalid config line " + std::to_string(line_no) +
                                        " in " + path + " (expected key = value)");
        }
        try {
            apply_key_value(config, content.substr(0, eq_pos), content.substr(eq_pos + 1));
        } catch (const std::exception& err) {
            throw std::invalid_argument("Config error in " + path + ":" +
                                        std::to_string(line_no) + ": " + err.what());
        }
    }
}

TrainConfig parse_train_args(int argc, char** argv, bool& show_help) {
    show_help = false;
    TrainConfig config;

    // Pass 1: find --help and --config so CLI flags always override config file values.
    std::string config_path;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            show_help = true;
            return config;
        }
        if (arg == "--config") {
            if (!config_path.empty()) {
                throw std::invalid_argument("--config may only be specified once");
            }
            config_path = std::string(require_value(argc, argv, i));
        }
    }

    if (!config_path.empty()) {
        load_config_file(config_path, config);
    }

    // Pass 2: apply CLI overrides on top of defaults / config file.
    const TokenizerType file_tokenizer = config.tokenizer;
    bool cli_set_tokenizer = false;
    bool cli_set_tokenizer_path = false;
    bool cli_set_checkpoint_path = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--config") {
            ++i;  // already handled in pass 1
        } else if (arg == "--tokenizer") {
            apply_key_value(config, "tokenizer", require_value(argc, argv, i));
            cli_set_tokenizer = true;
        } else if (arg == "--tokenizer-path") {
            apply_key_value(config, "tokenizer_path", require_value(argc, argv, i));
            cli_set_tokenizer_path = true;
        } else if (arg == "--train") {
            apply_key_value(config, "train_path", require_value(argc, argv, i));
        } else if (arg == "--val") {
            apply_key_value(config, "val_path", require_value(argc, argv, i));
        } else if (arg == "--checkpoint") {
            apply_key_value(config, "checkpoint_path", require_value(argc, argv, i));
            cli_set_checkpoint_path = true;
        } else if (arg == "--init-checkpoint") {
            apply_key_value(config, "init_checkpoint_path", require_value(argc, argv, i));
        } else if (arg == "--name") {
            apply_key_value(config, "name", require_value(argc, argv, i));
        } else if (arg == "--max-seq-len") {
            apply_key_value(config, "max_seq_len", require_value(argc, argv, i));
        } else if (arg == "--d-model") {
            apply_key_value(config, "d_model", require_value(argc, argv, i));
        } else if (arg == "--num-heads") {
            apply_key_value(config, "num_heads", require_value(argc, argv, i));
        } else if (arg == "--d-ff") {
            apply_key_value(config, "d_ff", require_value(argc, argv, i));
        } else if (arg == "--num-layers") {
            apply_key_value(config, "num_layers", require_value(argc, argv, i));
        } else if (arg == "--num-classes") {
            apply_key_value(config, "num_classes", require_value(argc, argv, i));
        } else if (arg == "--batch-size") {
            apply_key_value(config, "batch_size", require_value(argc, argv, i));
        } else if (arg == "--epochs") {
            apply_key_value(config, "epochs", require_value(argc, argv, i));
        } else if (arg == "--lr") {
            apply_key_value(config, "lr", require_value(argc, argv, i));
        } else if (arg == "--seed") {
            apply_key_value(config, "seed", require_value(argc, argv, i));
        } else if (arg == "--threads") {
            apply_key_value(config, "threads", require_value(argc, argv, i));
        } else {
            throw std::invalid_argument("Unknown flag: '" + std::string(arg) + "'");
        }
    }

    // If CLI switched tokenizer away from the config file's tokenizer without overriding
    // tokenizer_path / checkpoint_path, re-resolve those defaults for the new tokenizer.
    if (cli_set_tokenizer && config.tokenizer != file_tokenizer) {
        if (!cli_set_tokenizer_path) config.tokenizer_path.clear();
        if (!cli_set_checkpoint_path) config.checkpoint_path.clear();
    }

    finalize_defaults_and_validate(config);
    return config;
}

std::string train_usage(std::string_view program_name) {
    std::ostringstream os;
    os << "Usage: " << program_name << " [options]\n"
       << "\n"
       << "Options:\n"
       << "  --config <path>            Load key = value config file (CLI flags override)\n"
       << "  --tokenizer <type>         bpe | word_level (or word) [default: bpe]\n"
       << "  --tokenizer-path <path>    Override tokenizer file path\n"
       << "  --train <path>             Training TSV path [default: data/phrasebank/train.tsv]\n"
       << "  --val <path>               Validation TSV path [default: data/phrasebank/validation.tsv]\n"
       << "  --checkpoint <path>        Output best checkpoint path\n"
       << "  --init-checkpoint <path>   Optional starting weights for fine-tuning\n"
       << "  --name <str>               Run label printed in logs\n"
       << "  --max-seq-len <n>          Max sequence length incl. [CLS] [default: 128]\n"
       << "  --d-model <n>              Embedding width [default: 64]\n"
       << "  --num-heads <n>            Attention heads [default: 4]\n"
       << "  --d-ff <n>                 FFN hidden width [default: 256]\n"
       << "  --num-layers <n>           Encoder blocks [default: 2]\n"
       << "  --num-classes <n>          Output classes [default: 3]\n"
       << "  --batch-size <n>           Mini-batch size [default: 32]\n"
       << "  --epochs <n>               Number of epochs [default: 10]\n"
       << "  --lr <float>               Adam learning rate [default: 0.001]\n"
       << "  --seed <n>                 RNG seed [default: 42]\n"
       << "  --threads <n>              LibTorch CPU threads [default: 2]\n"
       << "  -h, --help                 Show this help message\n";
    return os.str();
}

}  // namespace slm
