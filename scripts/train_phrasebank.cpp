#include "training/adam.h"
#include "training/config.h"
#include "training/phrasebank.h"
#include "training/train.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

struct Metrics {
    double accuracy;
    double macro_f1;
    std::vector<double> per_class_f1;
};

slm::Bert make_model(const slm::TrainConfig& cfg, std::int64_t vocab_size) {
    return slm::Bert(vocab_size, cfg.max_seq_len, cfg.d_model,
                     cfg.num_heads, cfg.d_ff, cfg.num_layers, cfg.num_classes);
}

double train_epoch(slm::Bert& model, slm::Adam& optimizer,
                   std::vector<slm::PhraseBankExample>& examples,
                   std::size_t batch_size, std::mt19937& rng) {
    model->train();
    std::shuffle(examples.begin(), examples.end(), rng);
    double total_loss = 0;
    const auto rows = std::span(examples);
    for (std::size_t start = 0; start < rows.size(); start += batch_size) {
        const auto count = std::min(batch_size, rows.size() - start);
        const auto batch = slm::make_phrasebank_batch(rows.subspan(start, count));
        const auto loss = slm::train_step(model, optimizer, batch.token_ids, batch.labels,
                                          batch.key_padding_mask);
        TORCH_CHECK(std::isfinite(loss), "Non-finite training loss");
        total_loss += loss * static_cast<double>(count);
    }
    return total_loss / static_cast<double>(rows.size());
}

Metrics evaluate(slm::Bert& model, std::span<const slm::PhraseBankExample> rows,
                 std::size_t batch_size, std::int64_t num_classes) {
    model->eval();
    torch::NoGradGuard guard;
    const auto cls_count = static_cast<std::size_t>(num_classes);
    std::vector<int> actual(cls_count, 0), predicted(cls_count, 0), correct(cls_count, 0);
    for (std::size_t start = 0; start < rows.size(); start += batch_size) {
        const auto batch = slm::make_phrasebank_batch(
            rows.subspan(start, std::min(batch_size, rows.size() - start)));
        const auto logits = model->forward(batch.token_ids, batch.key_padding_mask);
        TORCH_CHECK(logits.isfinite().all().item<bool>(), "Non-finite validation logits");
        const auto predictions = logits.argmax(1);
        const auto ids = predictions.accessor<std::int64_t, 1>();
        const auto labels = batch.labels.accessor<std::int64_t, 1>();
        for (std::int64_t row = 0; row < batch.labels.size(0); ++row) {
            ++actual[static_cast<std::size_t>(labels[row])];
            ++predicted[static_cast<std::size_t>(ids[row])];
            if (ids[row] == labels[row]) ++correct[static_cast<std::size_t>(labels[row])];
        }
    }

    int total_correct = 0;
    double sum_f1 = 0;
    std::vector<double> per_class_f1(cls_count, 0.0);
    for (std::size_t cls = 0; cls < cls_count; ++cls) {
        total_correct += correct[cls];
        const int denominator = actual[cls] + predicted[cls];
        if (denominator > 0) {
            per_class_f1[cls] = 2.0 * correct[cls] / denominator;
            sum_f1 += per_class_f1[cls];
        }
    }
    return {static_cast<double>(total_correct) / static_cast<double>(rows.size()),
            sum_f1 / static_cast<double>(num_classes), per_class_f1};
}

void print_per_class(std::ostream& os, const std::vector<double>& f1) {
    if (f1.size() == 3) {
        os << "F1[neg/neu/pos] " << 100 * f1[0] << "%/" << 100 * f1[1] << "%/" << 100 * f1[2] << "%";
        return;
    }
    os << "F1[";
    for (std::size_t i = 0; i < f1.size(); ++i) {
        if (i > 0) os << '/';
        os << 100 * f1[i] << '%';
    }
    os << ']';
}

}  // namespace

int main(int argc, char** argv) {
    slm::TrainConfig cfg;
    bool show_help = false;
    try {
        cfg = slm::parse_train_args(argc, argv, show_help);
    } catch (const std::exception& error) {
        std::cerr << "Argument error: " << error.what() << "\n\n"
                  << slm::train_usage(argv[0]);
        return 1;
    }
    if (show_help) {
        std::cout << slm::train_usage(argv[0]);
        return 0;
    }

    try {
        torch::set_num_threads(cfg.num_threads);
        torch::manual_seed(cfg.seed);
        std::mt19937 rng(cfg.seed);

        const auto tokenizer = slm::load_tokenizer(cfg.tokenizer, cfg.tokenizer_path);
        const std::int64_t vocab_size = slm::tokenizer_vocab_size(tokenizer);
        const auto max_seq = static_cast<std::size_t>(cfg.max_seq_len);
        auto training = slm::load_phrasebank(cfg.train_path, tokenizer, max_seq);
        const auto validation = slm::load_phrasebank(cfg.val_path, tokenizer, max_seq);

        const std::filesystem::path checkpoint(cfg.checkpoint_path);
        if (checkpoint.has_parent_path()) {
            std::filesystem::create_directories(checkpoint.parent_path());
        }

        auto model = make_model(cfg, vocab_size);
        if (!cfg.init_checkpoint_path.empty()) {
            torch::load(model, cfg.init_checkpoint_path);
        }

        torch::optim::AdamOptions options(cfg.lr);
        slm::Adam optimizer(model->parameters(), options);

        std::cout << cfg.name
                  << " | tokenizer " << slm::to_string(cfg.tokenizer) << " (" << cfg.tokenizer_path << ")"
                  << " | vocab " << vocab_size
                  << " | " << training.size() << " train, " << validation.size() << " val\n"
                  << "Model: seq=" << cfg.max_seq_len
                  << " d=" << cfg.d_model
                  << " heads=" << cfg.num_heads
                  << " d_ff=" << cfg.d_ff
                  << " layers=" << cfg.num_layers
                  << " classes=" << cfg.num_classes
                  << " | Train: batch=" << cfg.batch_size
                  << " epochs=" << cfg.epochs
                  << " lr=" << cfg.lr
                  << " seed=" << cfg.seed
                  << " | ckpt=" << checkpoint.string() << std::endl;

        double best_f1 = -1;
        int best_epoch = 0;
        std::cout << std::fixed << std::setprecision(4);
        for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
            const auto loss = train_epoch(model, optimizer, training, cfg.batch_size, rng);
            const auto metrics = evaluate(model, validation, cfg.batch_size, cfg.num_classes);
            if (metrics.macro_f1 > best_f1) {
                auto pending = checkpoint;
                pending += ".tmp";
                torch::save(model, pending.string());
                std::filesystem::rename(pending, checkpoint);
                best_f1 = metrics.macro_f1;
                best_epoch = epoch;
            }
            std::cout << "Epoch " << epoch << '/' << cfg.epochs << " | train loss " << loss
                      << " | val accuracy " << 100 * metrics.accuracy << "%"
                      << " | val macro-F1 " << 100 * metrics.macro_f1 << "%"
                      << " | ";
            print_per_class(std::cout, metrics.per_class_f1);
            std::cout << (epoch == best_epoch ? " | checkpoint saved" : "") << std::endl;
        }

        auto restored = make_model(cfg, vocab_size);
        torch::load(restored, checkpoint.string());
        const auto metrics = evaluate(restored, validation, cfg.batch_size, cfg.num_classes);
        TORCH_CHECK(metrics.macro_f1 == best_f1, "Reloaded checkpoint score differs");
        std::cout << "Reloaded " << checkpoint.string() << " from epoch " << best_epoch
                  << " | val accuracy " << 100 * metrics.accuracy << "%"
                  << " | val macro-F1 " << 100 * metrics.macro_f1 << "%"
                  << " | ";
        print_per_class(std::cout, metrics.per_class_f1);
        std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << "PhraseBank training failed: " << error.what() << '\n';
        return 1;
    }
}
