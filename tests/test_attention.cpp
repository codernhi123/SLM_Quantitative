// Tests for slm::scaled_dot_product_attention.
// Expected numbers come from scripts/make_reference.py (plain NumPy).

#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bert/encoder/attention.h"

namespace {

const double kTol = 1e-6;

void expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}

void expect_close(const torch::Tensor& got, const torch::Tensor& want,
                  const std::string& what) {
    expect(got.sizes() == want.sizes(), what + ": wrong shape");
    if (!torch::allclose(got, want, /*rtol=*/0.0, /*atol=*/kTol)) {
        std::cerr << "  got:\n" << got << "\n  want:\n" << want << "\n";
        throw std::runtime_error(what + ": values differ");
    }
}

torch::Tensor make(const std::vector<double>& data, std::vector<int64_t> shape) {
    return torch::tensor(data, torch::kFloat64).reshape(shape);
}

// One sentence, 3 tokens, 4 dimensions. Same numbers as make_reference.py.
torch::Tensor Q() {
    return make({1.0, 0.0, 2.0, -1.0, 0.5, 1.5, -1.0, 0.0, -2.0, 1.0, 0.0, 1.0}, {1, 3, 4});
}
torch::Tensor K() {
    return make({0.0, 1.0, 1.0, 0.0, 1.0, -1.0, 0.5, 2.0, -0.5, 0.0, 1.5, 1.0}, {1, 3, 4});
}
torch::Tensor V() {
    return make({1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 1.0, 0.5, 2.0, -2.0, 0.0, 1.0}, {1, 3, 4});
}

void test_reference_no_mask() {
    auto r = slm::scaled_dot_product_attention(Q(), K(), V());
    expect_close(r.weights,
                 make({0.46583557, 0.17137133, 0.36279310,
                       0.59083081, 0.21735451, 0.19181468,
                       0.33149896, 0.12195165, 0.54654939}, {1, 3, 3}),
                 "weights");
    expect_close(r.output,
                 make({1.02005045, 0.20608493, 1.56887803, 2.31182104,
                       0.75710566, 0.79803226, 1.98984694, 2.66381518,
                       1.30264608, -0.43010085, 1.11644853, 1.93352106}, {1, 3, 4}),
                 "output");
}

void test_reference_padding_mask() {
    // The middle token is padding, so nobody may attend to it.
    auto mask = torch::tensor({0, 1, 0}).to(torch::kBool).reshape({1, 3});
    auto r = slm::scaled_dot_product_attention(Q(), K(), V(), mask);
    expect_close(r.weights,
                 make({0.56217650, 0.0, 0.43782350,
                       0.75491499, 0.0, 0.24508501,
                       0.37754067, 0.0, 0.62245933}, {1, 3, 3}),
                 "weights");
    expect_close(r.output,
                 make({1.43782350, 0.24870600, 1.68652950, 2.68652950,
                       1.24508501, 1.01965995, 2.26474496, 3.26474496,
                       1.62245933, -0.48983732, 1.13262201, 2.13262201}, {1, 3, 4}),
                 "output");
}

void test_shapes_and_rows_sum_to_one() {
    torch::manual_seed(0);
    // batch 2, 5 queries, 7 keys, dim 8, value_dim 6.
    auto q = torch::randn({2, 5, 8}, torch::kFloat64);
    auto k = torch::randn({2, 7, 8}, torch::kFloat64);
    auto v = torch::randn({2, 7, 6}, torch::kFloat64);
    auto r = slm::scaled_dot_product_attention(q, k, v);
    expect(r.output.sizes().vec() == std::vector<int64_t>{2, 5, 6}, "output shape");
    expect(r.weights.sizes().vec() == std::vector<int64_t>{2, 5, 7}, "weights shape");
    expect_close(r.weights.sum(-1), torch::ones({2, 5}, torch::kFloat64),
                 "each row of weights sums to 1");
    expect(r.weights.min().item<double>() >= 0.0, "weights are non-negative");
}

void test_identical_keys_give_uniform_attention() {
    // If every key is the same, every score is the same, so each query
    // attends equally to all tokens and the output is the mean of the values.
    torch::manual_seed(1);
    auto q = torch::randn({1, 3, 4}, torch::kFloat64);
    auto k = torch::randn({1, 1, 4}, torch::kFloat64).expand({1, 5, 4});
    auto v = torch::randn({1, 5, 4}, torch::kFloat64);
    auto r = slm::scaled_dot_product_attention(q, k, v);
    expect_close(r.weights, torch::full({1, 3, 5}, 0.2, torch::kFloat64), "weights");
    expect_close(r.output, v.mean(1, /*keepdim=*/true).expand({1, 3, 4}), "output");
}

void test_gradients_flow() {
    // Training needs gradients to pass through your function.
    torch::manual_seed(2);
    auto q = torch::randn({1, 3, 4}, torch::kFloat64).requires_grad_(true);
    auto k = torch::randn({1, 3, 4}, torch::kFloat64).requires_grad_(true);
    auto v = torch::randn({1, 3, 4}, torch::kFloat64).requires_grad_(true);
    auto r = slm::scaled_dot_product_attention(q, k, v);
    r.output.pow(2).sum().backward();
    expect(q.grad().defined() && k.grad().defined() && v.grad().defined(),
           "query, key and value all receive a gradient");
    expect(q.grad().abs().sum().item<double>() > 0.0, "query gradient is non-zero");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
            {"reference values, no mask", test_reference_no_mask},
            {"reference values, padding mask", test_reference_padding_mask},
            {"shapes and rows sum to 1", test_shapes_and_rows_sum_to_one},
            {"identical keys -> uniform attention", test_identical_keys_give_uniform_attention},
            {"gradients flow", test_gradients_flow},
    };

    int failed = 0;
    for (const auto& [name, fn] : tests) {
        try {
            fn();
            std::cout << "[PASS] " << name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << name << ": " << e.what() << "\n";
        }
    }
    std::cout << (tests.size() - failed) << "/" << tests.size() << " passed\n";
    return failed == 0 ? 0 : 1;
}
