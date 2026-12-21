#include "bert/positional/positional_encoding.h"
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
    slm::PositionalEncoding positions(7, 3);
    auto params = positions->named_parameters();
    expect(params.size() == 1 && params.contains("weight"),
           "expected one parameter named weight");
    const auto& matrix = positions->weight;
    expect(params["weight"].is_same(matrix), "member must be the registered tensor");
    expect(matrix.sizes() == torch::IntArrayRef({7, 3}), "expected shape [7, 3]");
    expect(matrix.requires_grad(), "position matrix must be trainable");
}

void test_initialization() {
    torch::manual_seed(42);
    slm::PositionalEncoding first(8, 64);
    slm::PositionalEncoding second(8, 64);
    const auto& matrix = first->weight;
    expect(torch::isfinite(matrix).all().item<bool>(), "initial values must be finite");
    expect(!matrix[0].equal(matrix[1]), "positions 0 and 1 should start distinct");
    expect(!matrix.equal(second->weight), "expected independent initial values");
}

void test_reference_batch() {
    slm::PositionalEncoding positions(4, 2);
    positions->to(torch::kFloat64);
    {
        torch::NoGradGuard guard;
        positions->weight.copy_(torch::tensor(
            {{0.5, -1.0}, {2.0, 0.25}, {-3.0, 4.0}, {9.0, 9.0}}, torch::kFloat64));
    }
    auto input = torch::tensor({{{1., 2.}, {1., 2.}, {1., 2.}},
                                {{0., 0.}, {-2., 3.}, {4., -1.}}}, torch::kFloat64);
    auto original = input.clone();
    auto expected = torch::tensor({{{1.5, 1.}, {3., 2.25}, {-2., 6.}},
                                   {{0.5, -1.}, {0., 3.25}, {1., 3.}}}, torch::kFloat64);
    auto out = positions->forward(input);
    expect(input.equal(original), "input was modified");
    expect(out.scalar_type() == torch::kFloat64, "expected float64 output");
    expect(out.equal(expected), "wrong vectors for the two sentences");
}

void test_toy_batch() {
    slm::TokenEmbedding tokens(32, 64);
    slm::PositionalEncoding positions(8, 64);
    auto ids = torch::tensor({{5, 2, 8, 5, 3}, {5, 2, 8, 2, 3}}, torch::kInt64);
    auto out = positions->forward(tokens->forward(ids));
    expect(out.sizes() == torch::IntArrayRef({2, 5, 64}), "expected [2, 5, 64]");
    expect(out.scalar_type() == torch::kFloat32, "expected float32 output");
    expect(out[0][0].equal(out[1][0]), "same token at the same position should match");
    expect(!out[0][0].equal(out[0][3]), "token 5 should differ at positions 0 and 3");
}

void test_variable_lengths() {
    slm::PositionalEncoding positions(5, 3);
    auto full = positions->forward(torch::zeros({1, 5, 3}));
    expect(full.equal(positions->weight.unsqueeze(0)), "wrong full-length output");
    auto single = positions->forward(torch::zeros({1, 1, 3}));
    expect(single.equal(full.narrow(1, 0, 1)), "a new sentence must restart at position 0");
}

void test_length_limit() {
    slm::PositionalEncoding positions(1, 3);
    positions->forward(torch::zeros({1, 1, 3}));
    auto too_long = torch::zeros({1, 2, 3});
    try {
        positions->forward(too_long);
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("accepted 2 tokens with max_seq_len = 1");
}

void test_gradients() {
    slm::PositionalEncoding positions(3, 2);
    auto input = torch::zeros({2, 2, 2}).requires_grad_(true);
    auto upstream = torch::tensor({{{1.f, 2.f}, {3.f, 4.f}},
                                   {{5.f, 6.f}, {7.f, 8.f}}});
    positions->forward(input).backward(upstream);
    expect(input.grad().defined() && input.grad().equal(upstream),
           "wrong gradient reaching the token embeddings");
    auto grad = positions->weight.grad();
    auto expected = torch::tensor({{6.f, 8.f}, {10.f, 12.f}, {0.f, 0.f}});
    expect(grad.defined() && grad.to_dense().equal(expected),
           "expected contributions from both sentences and zero for unused position 2");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"trainable position matrix registered", test_parameter},
        {"distinct initial positions", test_initialization},
        {"exact vectors in a float64 batch", test_reference_batch},
        {"repeated tokens in a toy batch", test_toy_batch},
        {"full length followed by one token", test_variable_lengths},
        {"rejects sequences above capacity", test_length_limit},
        {"gradients reach token embeddings and positions", test_gradients},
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
