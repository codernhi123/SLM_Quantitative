#include "tokenizer/bpe.h"
#include "tokenizer/word_level.h"
#include "training/config.h"

#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void print_usage(std::string_view prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "\n"
              << "Options:\n"
              << "  --tokenizer <type>     bpe | word_level (or word) [default: bpe]\n"
              << "  --bpe                  Alias for --tokenizer bpe\n"
              << "  --word-level           Alias for --tokenizer word_level\n"
              << "  --input <path>         Training TSV path [default: data/phrasebank/train.tsv]\n"
              << "  --output <path>        Output tokenizer file path\n"
              << "  --vocab-budget <n>     Total vocabulary size incl. specials [default: 2048]\n"
              << "  -h, --help             Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
    slm::TokenizerType type = slm::TokenizerType::BPE;
    std::string input_path = "data/phrasebank/train.tsv";
    std::string output_path;
    int vocab_budget = 2048;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "-h" || arg == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--bpe" || arg == "bpe") {
                type = slm::TokenizerType::BPE;
            } else if (arg == "--word-level" || arg == "word_level") {
                type = slm::TokenizerType::WordLevel;
            } else if (arg == "--tokenizer") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --tokenizer");
                type = slm::parse_tokenizer_type(argv[++i]);
            } else if (arg == "--input") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --input");
                input_path = argv[++i];
            } else if (arg == "--output") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --output");
                output_path = argv[++i];
            } else if (arg == "--vocab-budget") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --vocab-budget");
                std::size_t pos = 0;
                const std::string raw(argv[++i]);
                vocab_budget = std::stoi(raw, &pos);
                if (pos != raw.size() || vocab_budget <= 0) {
                    throw std::invalid_argument("Invalid --vocab-budget: " + raw);
                }
            } else {
                throw std::invalid_argument("Unknown flag: " + std::string(arg));
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "Argument error: " << error.what() << "\n\n";
        print_usage(argv[0]);
        return 1;
    }

    if (output_path.empty()) {
        output_path = (type == slm::TokenizerType::WordLevel)
            ? "data/tokenizer/word_level_vocab.txt"
            : "data/tokenizer/tokenizer_trained_state.txt";
    }

    std::ifstream input(input_path);
    std::string line;
    if (!std::getline(input, line) || line != "label\tsentence") {
        std::cerr << "Could not read the PhraseBank TSV header in " << input_path << '\n';
        return 1;
    }

    std::string corpus;
    std::size_t sentence_count = 0;
    while (std::getline(input, line)) {
        const auto separator = line.find('\t');
        if (separator == std::string::npos || separator + 1 == line.size()) {
            std::cerr << "Missing sentence on TSV line " << sentence_count + 2 << '\n';
            return 1;
        }
        corpus.append(line, separator + 1, std::string::npos);
        corpus.push_back('\n');
        ++sentence_count;
    }
    if (input.bad() || sentence_count == 0) {
        std::cerr << "Could not read training sentences from " << input_path << '\n';
        return 1;
    }

    try {
        if (type == slm::TokenizerType::WordLevel) {
            slm::word_level::Tokenizer tokenizer;
            tokenizer.train(corpus, vocab_budget);
            tokenizer.save(output_path);
            std::cout << "Trained word-level tokenizer on " << sentence_count
                      << " sentences with " << tokenizer.vocab_size()
                      << " token IDs. Saved to " << output_path << '\n';
        } else {
            slm::bpe::Tokenizer tokenizer;
            tokenizer.train(corpus, vocab_budget);
            tokenizer.save(output_path);
            std::cout << "Trained BPE tokenizer on " << sentence_count
                      << " sentences with " << tokenizer.vocab_size()
                      << " token IDs. Saved to " << output_path << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "Tokenizer training failed: " << error.what() << '\n';
        return 1;
    }
}
