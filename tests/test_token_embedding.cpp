#include "bert/tokenizer/token_embedding.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void test_parameter() {
    slm::TokenEmbedding embedding(7, 3);
    auto params = embedding->named_parameters();
    expect(params.size() == 1 && params.contains("weight"),
           "expected one parameter named weight");
    const auto& weight = embedding->weight;
    expect(params["weight"].is_same(weight), "embedding matrix must be the registered tensor");
    expect(weight.sizes() == torch::IntArrayRef({7, 3}), "expected embedding matrix shape [7, 3]");
    expect(weight.requires_grad(), "embedding matrix must be trainable");
}

void test_initialization() {
    torch::manual_seed(42);
    slm::TokenEmbedding first(32, 64);
    slm::TokenEmbedding second(32, 64);
    const auto& weight = first->weight;
    expect(torch::isfinite(weight).all().item<bool>(), "initial embedding matrix values must be finite");
    expect(!weight[0].equal(weight[1]), "different IDs should start with different vectors");
    expect(!weight.equal(second->weight), "two embedding matrices should start with independent values");
}

void test_toy_batch() {
    slm::TokenEmbedding embedding(32, 64);
    auto ids = torch::tensor({{5, 2, 8, 5, 3}, {5, 2, 8, 2, 3}}, torch::kInt64);
    auto out = embedding->forward(ids);
    expect(out.sizes() == torch::IntArrayRef({2, 5, 64}), "expected [2, 5, 64]");
    expect(out.scalar_type() == torch::kFloat32, "expected default float32 output");
    expect(out[0][0].equal(out[0][3]), "repeated ID 5 changed across positions");
    expect(out[0][1].equal(out[1][3]), "repeated ID 2 changed across sentences");
}

void test_reference_values() {
    slm::TokenEmbedding embedding(4, 2);
    embedding->to(torch::kFloat64);
    {
        torch::NoGradGuard guard;
        embedding->weight.copy_(torch::tensor({{1.5, -2.0}, {0.0, 4.0},
                                               {-3.0, 0.5}, {7.0, 9.0}}, torch::kFloat64));
    }
    auto ids = torch::tensor({{3, 0, 2}, {1, 2, 0}}, torch::kInt64);
    auto expected = torch::tensor({{{7.0, 9.0}, {1.5, -2.0}, {-3.0, 0.5}},
                                   {{0.0, 4.0}, {-3.0, 0.5}, {1.5, -2.0}}}, torch::kFloat64);
    auto out = embedding->forward(ids);
    expect(out.scalar_type() == torch::kFloat64, "output must follow the embedding matrix dtype");
    expect(out.equal(expected), "token vectors differ from the reference batch");
}

void test_single_token() {
    slm::TokenEmbedding embedding(5, 3);
    auto out = embedding->forward(torch::full({1, 1}, 4, torch::kInt64));
    expect(out.sizes() == torch::IntArrayRef({1, 1, 3}), "expected [1, 1, 3]");
    expect(out[0][0].equal(embedding->weight[4]), "wrong vector for the last valid ID");
}

void test_weight_update() {
    slm::TokenEmbedding embedding(4, 3);
    auto ids = torch::tensor({{1, 2, 1}}, torch::kInt64);
    auto before = embedding->forward(ids).detach().clone();
    {
        torch::NoGradGuard guard;
        embedding->weight[1].add_(1.0);
    }
    auto after = embedding->forward(ids);
    expect(after[0][0].equal(before[0][0] + 1.0), "updated embedding matrix missing from next forward");
    expect(after[0][2].equal(after[0][0]), "update must reach both occurrences");
    expect(after[0][1].equal(before[0][1]), "unrelated token changed");
}

void test_gradients() {
    slm::TokenEmbedding embedding(4, 2);
    auto ids = torch::tensor({{2, 0}, {1, 2}}, torch::kInt64);
    auto out = embedding->forward(ids);
    expect(out.requires_grad(), "output must be connected to the trainable embedding matrix");
    auto upstream = torch::tensor({{{1.f, 2.f}, {3.f, 4.f}},
                                   {{5.f, 6.f}, {7.f, 8.f}}});
    out.backward(upstream);
    auto grad = embedding->weight.grad();
    expect(grad.defined(), "embedding matrix received no gradient");
    auto expected = torch::tensor({{3.f, 4.f}, {5.f, 6.f}, {8.f, 10.f}, {0.f, 0.f}});
    expect(grad.to_dense().equal(expected), "expected both contributions for ID 2 and zero for ID 3");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"trainable embedding matrix registered with the requested shape", test_parameter},
        {"finite, independently initialized vectors", test_initialization},
        {"toy batch and repeated IDs", test_toy_batch},
        {"exact vectors in batch order, float64", test_reference_values},
        {"single token preserves both dimensions", test_single_token},
        {"embedding matrix updates appear on the next forward", test_weight_update},
        {"gradients for repeated and unused IDs", test_gradients},
    };

    int failed = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "[PASS] " << name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << name << ": " << e.what() << "\n";
        }
    }
    std::cout << (tests.size() - failed) << "/" << tests.size() << " passed\n";
    return failed == 0 ? 0 : 1;
}
