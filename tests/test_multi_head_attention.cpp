// Tests for slm::MultiHeadAttention.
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
#include "bert/encoder/multi_head_attention.h"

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

// Builds the module in float64 so results can be compared to NumPy at 1e-6.
slm::MultiHeadAttention make_mha(int64_t d_model, int64_t num_heads) {
    slm::MultiHeadAttention mha(d_model, num_heads);
    mha->to(torch::kFloat64);
    return mha;
}

void set_weights(slm::MultiHeadAttention& mha, const torch::Tensor& wq,
                 const torch::Tensor& wk, const torch::Tensor& wv,
                 const torch::Tensor& wo) {
    torch::NoGradGuard no_grad;
    mha->w_q.copy_(wq);
    mha->w_k.copy_(wk);
    mha->w_v.copy_(wv);
    mha->w_o.copy_(wo);
}

// Same numbers as make_reference.py: 2 sentences, 3 tokens, d_model 4, 2 heads.
torch::Tensor X() {
    return make({1.0, 0.0, 2.0, -1.0,   0.5, 1.5, -1.0, 0.0,   -2.0, 1.0, 0.0, 1.0,
                 0.0, 1.0, 1.0, 0.0,    1.0, -1.0, 0.5, 2.0,   -0.5, 0.0, 1.5, 1.0},
                {2, 3, 4});
}
torch::Tensor Wq() {
    return make({0.5, -0.5, 1.0, 0.0,  0.0, 1.0, -1.0, 0.5,
                 1.0, 0.0, 0.5, -0.5,  -0.5, 0.5, 0.0, 1.0}, {4, 4});
}
torch::Tensor Wk() {
    return make({1.0, 0.0, -0.5, 0.5,  0.5, -1.0, 0.0, 1.0,
                 0.0, 0.5, 1.0, 0.0,   -1.0, 0.0, 0.5, 0.5}, {4, 4});
}
torch::Tensor Wv() {
    return make({0.0, 1.0, 0.5, -1.0,  1.0, 0.0, -0.5, 0.0,
                 0.5, 0.5, 0.0, 1.0,   0.0, -1.0, 1.0, 0.5}, {4, 4});
}
torch::Tensor Wo() {
    return make({1.0, 0.5, 0.0, 0.0,  0.0, 1.0, 0.5, 0.0,
                 0.0, 0.0, 1.0, 0.5,  0.5, 0.0, 0.0, 1.0}, {4, 4});
}

void test_rejects_d_model_not_divisible_by_heads() {
    // 6 dimensions cannot be split evenly into 4 heads.
    try {
        slm::MultiHeadAttention mha(6, 4);
    } catch (const std::exception& e) {
        expect(std::string(e.what()).find("not implemented") == std::string::npos,
               std::string("constructor: ") + e.what());
        return;  // threw for the right reason
    }
    throw std::runtime_error("MultiHeadAttention(6, 4) should throw");
}

void test_parameters_registered() {
    // Only registered parameters are trained and saved.
    torch::manual_seed(0);
    slm::MultiHeadAttention mha(8, 2);
    auto params = mha->named_parameters();
    expect(params.size() == 4, "exactly 4 parameters are registered");
    const std::vector<std::pair<std::string, torch::Tensor>> members = {
        {"w_q", mha->w_q}, {"w_k", mha->w_k}, {"w_v", mha->w_v}, {"w_o", mha->w_o}};
    for (const auto& [name, member] : members) {
        expect(params.contains(name), name + " is registered under that name");
        expect(params[name].is_same(member), name + ": member is the registered tensor");
        expect(member.sizes() == torch::IntArrayRef({8, 8}), name + " is [d_model, d_model]");
        expect(member.requires_grad(), name + " requires grad");
        expect(member.std().item<double>() > 0.0,
               name + " is randomly initialized (not all equal)");
    }
}

void test_shapes_and_rows_sum_to_one() {
    // batch 3, 5 tokens, d_model 8, 4 heads (batch != heads on purpose).
    torch::manual_seed(1);
    auto mha = make_mha(8, 4);
    auto x = torch::randn({3, 5, 8}, torch::kFloat64);
    auto r = mha(x);
    expect(r.output.sizes().vec() == std::vector<int64_t>{3, 5, 8}, "output shape");
    expect(r.weights.sizes().vec() == std::vector<int64_t>{3, 4, 5, 5}, "weights shape");
    expect_close(r.weights.sum(-1), torch::ones({3, 4, 5}, torch::kFloat64),
                 "each row of weights sums to 1");
    expect(r.weights.min().item<double>() >= 0.0, "weights are non-negative");
}

void test_one_head_identity_weights_matches_single_head() {
    // With 1 head and every weight matrix = identity, multi-head attention
    // is exactly scaled_dot_product_attention(x, x, x).
    torch::manual_seed(2);
    auto mha = make_mha(4, 1);
    auto eye = torch::eye(4, torch::kFloat64);
    set_weights(mha, eye, eye, eye, eye);
    auto x = torch::randn({2, 3, 4}, torch::kFloat64);
    auto mask = torch::tensor({0, 0, 0, 0, 1, 0}).to(torch::kBool).reshape({2, 3});
    auto got = mha(x, mask);
    auto want = slm::scaled_dot_product_attention(x, x, x, mask);
    expect_close(got.output, want.output, "output");
    expect_close(got.weights, want.weights.unsqueeze(1), "weights");
}

void test_reference_no_mask() {
    auto mha = make_mha(4, 2);
    set_weights(mha, Wq(), Wk(), Wv(), Wo());
    auto r = mha(X());
    expect_close(r.weights,
                 make({0.37039956, 0.62949152, 0.00010892,
                       0.33766263, 0.03545075, 0.62688662,
                       0.22432639, 0.00247266, 0.77320094,
                       0.49912815, 0.00174370, 0.49912815,
                       0.01887159, 0.96385326, 0.01727515,
                       0.00131855, 0.99790560, 0.00077585,
                       0.41213701, 0.34535716, 0.24250583,
                       0.45841671, 0.24691896, 0.29466434,
                       0.39251671, 0.34377817, 0.26370513,
                       0.37838841, 0.37838841, 0.24322318,
                       0.18490856, 0.11885684, 0.69623460,
                       0.33246697, 0.30434203, 0.36319100}, {2, 2, 3, 3}),
                 "weights");
    expect_close(r.output,
                 make({1.74738445, 1.61087191, 0.05543595, 1.24476890,
                       0.30342190, -0.36767197, -0.93383598, -1.64315621,
                       0.25287025, -1.14662365, -1.32331183, -1.74425950,
                       1.12888729, 0.03570476, 1.01097404, 1.73983477,
                       1.71589583, 0.18473793, 0.69780262, 2.37806957,
                       1.22502802, 0.00500603, 0.88950880, 1.90220841}, {2, 3, 4}),
                 "output");
}

void test_reference_padding_mask() {
    // Sentence 0 has no padding; in sentence 1 the last token is padding.
    // Batch = heads = 2 here, so a mask applied along the wrong dimension
    // gives wrong numbers instead of a crash.
    auto mha = make_mha(4, 2);
    set_weights(mha, Wq(), Wk(), Wv(), Wo());
    auto mask = torch::tensor({0, 0, 0, 0, 0, 1}).to(torch::kBool).reshape({2, 3});
    auto r = mha(X(), mask);
    expect_close(r.weights,
                 make({0.37039956, 0.62949152, 0.00010892,
                       0.33766263, 0.03545075, 0.62688662,
                       0.22432639, 0.00247266, 0.77320094,
                       0.49912815, 0.00174370, 0.49912815,
                       0.01887159, 0.96385326, 0.01727515,
                       0.00131855, 0.99790560, 0.00077585,
                       0.54407944, 0.45592056, 0.0,
                       0.64992702, 0.35007298, 0.0,
                       0.53309716, 0.46690284, 0.0,
                       0.50000000, 0.50000000, 0.0,
                       0.60872161, 0.39127839, 0.0,
                       0.52208271, 0.47791729, 0.0}, {2, 2, 3, 3}),
                 "weights");
    expect_close(r.output,
                 make({1.74738445, 1.61087191, 0.05543595, 1.24476890,
                       0.30342190, -0.36767197, -0.93383598, -1.64315621,
                       0.25287025, -1.14662365, -1.32331183, -1.74425950,
                       0.84917875, 0.16718868, 1.21504965, 1.37500000,
                       1.11451620, 0.41857667, 0.90067875, 1.23909799,
                       0.82998929, 0.14110576, 1.13089623, 1.34739661}, {2, 3, 4}),
                 "output");
}

void test_padded_keys_get_zero_weight_in_every_head() {
    // 3 sentences with different amounts of padding, 4 heads.
    torch::manual_seed(3);
    auto mha = make_mha(8, 4);
    auto x = torch::randn({3, 5, 8}, torch::kFloat64);
    auto mask = torch::tensor({0, 0, 0, 0, 0,
                               0, 0, 0, 1, 1,
                               0, 0, 1, 1, 1}).to(torch::kBool).reshape({3, 5});
    auto r = mha(x, mask);
    expect(torch::isfinite(r.output).all().item<bool>(), "output has no NaN or inf");
    for (int64_t b = 0; b < 3; ++b) {
        for (int64_t k = 0; k < 5; ++k) {
            // weights[b, all heads, all queries, key k]
            auto column = r.weights.select(0, b).select(-1, k);
            bool padded = mask[b][k].item<bool>();
            if (padded) {
                expect(column.abs().max().item<double>() == 0.0,
                       "sentence " + std::to_string(b) + ", padded key " +
                           std::to_string(k) + " gets zero weight in every head");
            }
        }
    }
    expect_close(r.weights.sum(-1), torch::ones({3, 4, 5}, torch::kFloat64),
                 "rows still sum to 1");
}

void test_gradients_flow() {
    // Training needs gradients to reach the input and all four weight matrices.
    torch::manual_seed(4);
    auto mha = make_mha(8, 2);
    auto x = torch::randn({2, 3, 8}, torch::kFloat64).requires_grad_(true);
    mha(x).output.pow(2).sum().backward();
    expect(x.grad().defined(), "x receives a gradient");
    const std::vector<std::pair<std::string, torch::Tensor>> members = {
        {"w_q", mha->w_q}, {"w_k", mha->w_k}, {"w_v", mha->w_v}, {"w_o", mha->w_o}};
    for (const auto& [name, member] : members) {
        expect(member.grad().defined() && member.grad().abs().sum().item<double>() > 0.0,
               name + " receives a non-zero gradient");
    }
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"d_model not divisible by heads -> throws", test_rejects_d_model_not_divisible_by_heads},
        {"parameters registered", test_parameters_registered},
        {"shapes and rows sum to 1", test_shapes_and_rows_sum_to_one},
        {"1 head + identity weights == single-head attention",
         test_one_head_identity_weights_matches_single_head},
        {"reference values, no mask", test_reference_no_mask},
        {"reference values, per-sentence padding mask", test_reference_padding_mask},
        {"padded keys get zero weight in every head",
         test_padded_keys_get_zero_weight_in_every_head},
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
