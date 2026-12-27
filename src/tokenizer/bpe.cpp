#include "tokenizer/bpe.h"

#include <stdexcept>

namespace slm::bpe {

Tokenizer::Tokenizer() = default;

void Tokenizer::train(const std::string& corpus, int32_t vocab_size) {
    throw std::logic_error("Tokenizer::train not implemented");
}

std::vector<int32_t> Tokenizer::encode(std::string_view raw_str) const {
    throw std::logic_error("Tokenizer::encode not implemented");
}

int32_t Tokenizer::vocab_size() const {
    throw std::logic_error("Tokenizer::vocab_size not implemented");
}

void Tokenizer::save(std::string file_path) const {
    throw std::logic_error("Tokenizer::save not implemented");
}

void Tokenizer::load(std::string file_path) {
    throw std::logic_error("Tokenizer::load not implemented");
}

std::string Tokenizer::decode(const std::vector<int32_t>& tids) const {
    throw std::logic_error("Tokenizer::decode not implemented");
}

}  // namespace slm::bpe
