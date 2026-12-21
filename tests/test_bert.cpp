#include "bert/bert.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void test_bert(int64_t num_layers, int64_t num_classes) {
    torch::manual_seed(42);
    slm::Bert model(32, 16, 64, 4, 256, num_layers, num_classes);

    // ID 0 is [CLS]. The two sentences have different amounts of padding.
    auto ids = torch::tensor({{0, 1, 2, 1, 4}, {0, 3, 4, 2, 5}}, torch::kInt64);
    auto mask = torch::tensor({{false, false, false, false, true},
                               {false, false, false, true, true}}, torch::kBool);
    auto scores = model->forward(ids, mask);
    expect(scores.sizes() == torch::IntArrayRef({2, num_classes}), "wrong logits shape");
    expect(scores.isfinite().all().item<bool>(), "non-finite logits");

    {
        torch::NoGradGuard guard;
        auto changed = model->forward(ids.masked_fill(mask, 15), mask);
        expect(torch::allclose(scores, changed), "masked IDs affected the logits");
        expect(!torch::allclose(scores, model->forward(ids)), "removing the mask had no effect");

        auto unpadded = ids.narrow(0, 1, 1).narrow(1, 0, 3);
        auto single = model->forward(unpadded);
        expect(single.sizes() == torch::IntArrayRef({1, num_classes}), "lost batch dimension");
        expect(torch::allclose(scores[1], single[0], 1e-5, 1e-5),
               "second sentence differs when run alone without padding");
    }

    auto labels = torch::tensor({1, 0}, torch::kInt64);
    torch::nn::functional::cross_entropy(scores, labels).backward();
    auto params = model->named_parameters();
    // Two embedding matrices, two classifier parameters and 12 tensors per block.
    const size_t expected = 4 + 12 * num_layers;
    expect(params.size() == expected, "expected " + std::to_string(expected) +
                                      " parameter tensors, got " + std::to_string(params.size()));
    for (const auto& parameter : params) {
        auto grad = parameter.value().grad();
        expect(grad.defined(), parameter.key() + " received no gradient");
        expect(grad.isfinite().all().item<bool>(), parameter.key() + " has a non-finite gradient");
        expect(grad.abs().sum().item<double>() > 0, parameter.key() + " has an all-zero gradient");
    }
}

}  // namespace

int main() {
    torch::set_num_threads(1);
    int failed = 0;
    for (int layers : {1, 2, 3}) {
        const int classes = layers == 2 ? 2 : 3;
        const auto name = "BERT with " + std::to_string(layers) + " encoder block(s) and " +
                          std::to_string(classes) + " classes";
        try {
            test_bert(layers, classes);
            std::cout << "[PASS] " << name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << name << ": " << e.what() << "\n";
        }
    }
    std::cout << (3 - failed) << "/3 passed\n";
    return failed == 0 ? 0 : 1;
}
