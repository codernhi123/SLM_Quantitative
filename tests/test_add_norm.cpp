// Tests for slm::LayerNorm and slm::add_norm.
// Expected numbers come from scripts/make_encoder_reference.py (pure Python).

#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bert/encoder/add_norm.h"

namespace {

const double kTol = 1e-6;

void expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}

// LayerNorm divides by sqrt(var + eps), so its output variance is
// var/(var + eps), which is just under 1 -- off by eps/var. On unit-scale
// input that is about 1e-5, ten times kTol, so variance assertions need their
// own looser tolerance. 1e-4 is still far tighter than any real bug: the
// unbiased-variance mistake moves the variance by 1/d_model (0.0625 at
// d_model 16) and gamma = 0 moves it by 1.
const double kVarTol = 1e-4;

void expect_close(const torch::Tensor& got, const torch::Tensor& want,
                  const std::string& what, double atol = kTol) {
    expect(got.sizes() == want.sizes(), what + ": wrong shape");
    if (!torch::allclose(got, want, /*rtol=*/0.0, atol)) {
        std::cerr << "  got:\n" << got << "\n  want:\n" << want << "\n";
        throw std::runtime_error(what + ": values differ");
    }
}

torch::Tensor make(const std::vector<double>& data, std::vector<int64_t> shape) {
    return torch::tensor(data, torch::kFloat64).reshape(shape);
}

// Builds the module in float64 so results can be compared to Python at 1e-6.
slm::LayerNorm make_ln(int64_t d_model) {
    slm::LayerNorm ln(d_model);
    ln->to(torch::kFloat64);
    return ln;
}

void set_params(slm::LayerNorm& ln, const torch::Tensor& gamma,
                const torch::Tensor& beta) {
    torch::NoGradGuard no_grad;
    ln->gamma.copy_(gamma);
    ln->beta.copy_(beta);
}

// Same numbers as make_encoder_reference.py: 2 sentences, 3 tokens, d_model 4.
torch::Tensor X() {
    return make({1.0, 0.0, 2.0, -1.0,   0.5, 1.5, -1.0, 0.0,   -2.0, 1.0, 0.0, 1.0,
                 0.0, 1.0, 1.0, 0.0,    1.0, -1.0, 0.5, 2.0,   -0.5, 0.0, 1.5, 1.0},
                {2, 3, 4});
}
torch::Tensor Y() {
    return make({1.0, 2.0, 3.0, 4.0,    -1.0, 0.0, 1.0, 0.5,   2.0, -2.0, 0.0, 1.0,
                 1.0, 0.0, 2.0, -1.0,   0.5, 1.5, -1.0, 0.0,   -2.0, 1.0, 0.0, 1.0},
                {2, 3, 4});
}
torch::Tensor Gamma1() { return make({1.0, 1.25, 1.5, 1.0}, {4}); }
torch::Tensor Beta1() { return make({-0.125, 0.125, -0.125, 0.125}, {4}); }

// Mean and biased variance over the last dimension, written out rather than
// using Tensor::var, whose default correction has changed between versions.
std::pair<torch::Tensor, torch::Tensor> moments(const torch::Tensor& t) {
    auto mean = t.mean(-1);
    auto var = (t - mean.unsqueeze(-1)).pow(2).mean(-1);
    return {mean, var};
}

void test_parameters_registered() {
    // Only registered parameters are trained and saved.
    slm::LayerNorm ln(8);
    auto params = ln->named_parameters();
    expect(params.size() == 2, "exactly 2 parameters are registered");
    const std::vector<std::pair<std::string, torch::Tensor>> members = {
        {"gamma", ln->gamma}, {"beta", ln->beta}};
    for (const auto& [name, member] : members) {
        expect(params.contains(name), name + " is registered under that name");
        expect(params[name].is_same(member), name + ": member is the registered tensor");
        expect(member.sizes() == torch::IntArrayRef({8}), name + " is [d_model]");
        expect(member.requires_grad(), name + " requires grad");
    }
    expect_close(ln->gamma.to(torch::kFloat64), torch::ones({8}, torch::kFloat64),
                 "gamma starts at 1");
    expect_close(ln->beta.to(torch::kFloat64), torch::zeros({8}, torch::kFloat64),
                 "beta starts at 0");
}

void test_normalizes_each_token() {
    // With the starting gamma = 1 and beta = 0, every token comes out with
    // mean 0 and variance 1 (to within eps/var -- see kVarTol).
    torch::manual_seed(0);
    auto ln = make_ln(16);
    // Deliberately far from normalised already: big mean, big spread.
    auto x = torch::randn({3, 5, 16}, torch::kFloat64) * 17.0 + 40.0;
    auto [mean, var] = moments(ln->forward(x));
    expect_close(mean, torch::zeros({3, 5}, torch::kFloat64), "each token has mean 0");
    expect_close(var, torch::ones({3, 5}, torch::kFloat64), "each token has variance 1",
                 kVarTol);
}

void test_biased_variance() {
    // The variance divides by d_model, not d_model - 1. Using the unbiased one
    // scales the output by sqrt((n-1)/n), which this catches: with n = 4 that
    // is a 13% error, far outside the tolerance.
    auto ln = make_ln(4);
    auto x = make({0.0, 1.0, 2.0, 3.0}, {1, 4});
    // mean 1.5, biased variance 1.25, so the first entry is -1.5/sqrt(1.25+eps).
    auto want = make({-1.34163542, -0.44721181, 0.44721181, 1.34163542}, {1, 4});
    expect_close(ln->forward(x), want, "biased variance");
}

void test_gamma_and_beta_are_applied() {
    // y = gamma * normalised + beta, elementwise along the last dimension.
    torch::manual_seed(1);
    auto plain = make_ln(4);                       // gamma = 1, beta = 0
    auto scaled = make_ln(4);
    set_params(scaled, Gamma1(), Beta1());
    auto x = torch::randn({2, 3, 4}, torch::kFloat64);
    expect_close(scaled->forward(x),
                 plain->forward(x) * Gamma1() + Beta1(),
                 "gamma scales and beta shifts");
}

void test_reference_values() {
    auto ln = make_ln(4);
    set_params(ln, Gamma1(), Beta1());
    expect_close(ln->forward(X()),
                 make({0.32221181, -0.43401476, 1.88745313, -1.21663542,
                       0.15234839, 1.85842745, -2.20511294, -0.15234839,
                       -1.75798772, 1.14561732, -0.12500000, 0.94149386,
                       -1.12498000, 1.37497500, 1.37497000, -0.87498000,
                       0.22140868, -1.75138037, -0.29820434, 1.39516517,
                       -1.38990094, -0.66556309, 1.77235142, 0.75745047}, {2, 3, 4}),
                 "LayerNorm(X)");
}

void test_each_token_normalized_independently() {
    // The mean and variance are over the last dimension only. Here sentence 1
    // is sentence 0 blown up by 100 and shifted by 50: if the statistics were
    // taken over the batch or over the tokens, sentence 0 would be crushed to
    // nearly nothing. Each token must come out the same as when it is
    // normalised entirely on its own.
    torch::manual_seed(2);
    auto ln = make_ln(4);
    set_params(ln, Gamma1(), Beta1());
    auto small = torch::randn({1, 3, 4}, torch::kFloat64);
    auto x = torch::cat({small, small * 100.0 + 50.0}, 0);  // [2, 3, 4]
    auto got = ln->forward(x);
    for (int64_t b = 0; b < 2; ++b) {
        for (int64_t t = 0; t < 3; ++t) {
            auto alone = ln->forward(x[b][t].reshape({1, 4})).reshape({4});
            expect_close(got[b][t], alone,
                         "sentence " + std::to_string(b) + ", token " +
                             std::to_string(t) + " matches normalising it alone");
        }
    }
}

void test_constant_input_is_finite() {
    // A token whose values are all equal has variance 0. Without eps inside
    // the square root this divides by zero and gives NaN. The result should be
    // exactly beta, since x - mean is 0.
    auto ln = make_ln(4);
    set_params(ln, Gamma1(), Beta1());
    auto got = ln->forward(torch::full({2, 3, 4}, 7.0, torch::kFloat64));
    expect(torch::isfinite(got).all().item<bool>(), "no NaN or inf on constant input");
    expect_close(got, Beta1().expand({2, 3, 4}), "constant input gives beta");
}

void test_gradients_flow() {
    // Training needs gradients to reach the input, gamma and beta.
    torch::manual_seed(3);
    auto ln = make_ln(8);
    auto x = torch::randn({2, 3, 8}, torch::kFloat64).requires_grad_(true);
    // Squaring alone would leave gamma's gradient at zero by symmetry, so this
    // uses a lopsided loss. It starts at 1, not 0, so that every channel
    // carries some weight: arange(8) would give channel 0 a weight of zero and
    // leave gamma[0] and beta[0] with no gradient at all, hidden by the sum.
    (ln->forward(x) * torch::arange(1, 9, torch::kFloat64)).pow(2).sum().backward();
    expect(x.grad().defined() && x.grad().abs().sum().item<double>() > 0.0,
           "x receives a non-zero gradient");
    const std::vector<std::pair<std::string, torch::Tensor>> members = {
        {"gamma", ln->gamma}, {"beta", ln->beta}};
    for (const auto& [name, member] : members) {
        expect(member.grad().defined() && member.grad().abs().sum().item<double>() > 0.0,
               name + " receives a non-zero gradient");
    }
}

void test_add_norm_matches_norm_of_sum() {
    // add_norm(x, y) is norm(x + y): the residual is added before normalising.
    auto ln = make_ln(4);
    set_params(ln, Gamma1(), Beta1());
    auto got = slm::add_norm(X(), Y(), ln);
    expect_close(got,
                 make({-0.94149386, -0.89561732, 2.32448158, 0.12500000,
                       -1.30820514, 2.02657969, -0.88563187, 0.29402931,
                       -0.35441477, -1.30884230, -0.46912215, 1.73090338,
                       -0.12500000, 0.12500000, 1.99631504, -1.28921003,
                       0.52594102, -0.36320577, -2.27310538, 1.29669384,
                       -1.82205356, 0.47855282, 0.72352678, 0.97352678}, {2, 3, 4}),
                 "add_norm(X, Y)");
    expect_close(got, ln->forward(X() + Y()), "add_norm(x, y) == norm(x + y)");
}

void test_add_norm_passes_gradient_through_the_residual() {
    // The point of the skip connection: even if the sublayer contributes
    // nothing at all, the gradient still reaches the input through the add.
    torch::manual_seed(4);
    auto ln = make_ln(4);
    auto x = torch::randn({2, 3, 4}, torch::kFloat64).requires_grad_(true);
    auto dead_sublayer = torch::zeros({2, 3, 4}, torch::kFloat64);
    slm::add_norm(x, dead_sublayer, ln).pow(2).sum().backward();
    expect(x.grad().defined() && x.grad().abs().sum().item<double>() > 0.0,
           "x receives a non-zero gradient through the residual path");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"parameters registered, gamma = 1 and beta = 0", test_parameters_registered},
        {"each token normalised to mean 0, variance 1", test_normalizes_each_token},
        {"variance is the biased one", test_biased_variance},
        {"gamma scales and beta shifts", test_gamma_and_beta_are_applied},
        {"reference values", test_reference_values},
        {"each token normalised independently", test_each_token_normalized_independently},
        {"constant input stays finite", test_constant_input_is_finite},
        {"gradients flow", test_gradients_flow},
        {"add_norm(x, y) == norm(x + y)", test_add_norm_matches_norm_of_sum},
        {"add_norm passes gradient through the residual",
         test_add_norm_passes_gradient_through_the_residual},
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
