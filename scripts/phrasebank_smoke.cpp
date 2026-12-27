#include "training/adam.h"
#include "training/phrasebank.h"
#include "training/train.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>

int main() {
    try {
        torch::set_num_threads(1);
        torch::manual_seed(42);
        constexpr std::int64_t max_seq_len = 128;
        slm::bpe::Tokenizer tokenizer;
        tokenizer.load("data/tokenizer/tokenizer_trained_state.txt");
        const auto examples = slm::load_phrasebank("data/phrasebank/train.tsv", tokenizer, max_seq_len);
        const auto batch = slm::make_phrasebank_batch(
            std::span(examples).first(std::min<std::size_t>(16, examples.size())));

        slm::Bert model(tokenizer.vocab_size(), max_seq_len, 64, 4, 256, 2, 3);
        slm::Adam optimizer(model->parameters());
        const std::vector<std::int64_t> shape{batch.labels.size(0), 3};
        const auto pad_id = static_cast<std::int64_t>(slm::bpe::SpecialToken::PAD);
        TORCH_CHECK(batch.key_padding_mask.equal(batch.token_ids.eq(pad_id)), "Invalid padding mask");
        TORCH_CHECK(batch.key_padding_mask.any().item<bool>(), "Expected a batch with padding");
        {
            torch::NoGradGuard guard;
            const auto logits = model->forward(batch.token_ids, batch.key_padding_mask);
            TORCH_CHECK(logits.sizes() == torch::IntArrayRef(shape), "Unexpected PhraseBank logits shape");
            TORCH_CHECK(logits.isfinite().all().item<bool>(), "Non-finite logits");
        }

        const auto before = model->classifier->weight.detach().clone();
        const auto loss = slm::train_step(model, optimizer, batch.token_ids, batch.labels,
                                          batch.key_padding_mask);
        TORCH_CHECK(std::isfinite(loss), "Non-finite training loss");
        TORCH_CHECK(!model->classifier->weight.equal(before), "Classifier weights did not update");
        std::cout << "Loaded " << examples.size() << " sentences. Batch "
                  << batch.token_ids.sizes() << ", logits " << torch::IntArrayRef(shape)
                  << ", loss " << loss << ". Classifier weights updated.\n";
    } catch (const std::exception& error) {
        std::cerr << "PhraseBank smoke test failed: " << error.what() << '\n';
        return 1;
    }
}
