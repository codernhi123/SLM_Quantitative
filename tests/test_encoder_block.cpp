// Tests for slm::EncoderBlock.
// Expected numbers come from scripts/make_encoder_reference.py (pure Python).

#include <cmath>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bert/encoder/encoder_block.h"

namespace {

const double kTol = 1e-6;

void expect(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error(what);
}

// See the note in tests/test_add_norm.cpp: a LayerNorm's output variance is
// var/(var + eps), not exactly 1, so variance assertions get their own looser
// tolerance. In a post-norm block the tensor entering norm2 is h + MLP(h) with
// h already normalised, so its variance is around 1 and the gap is about 1e-5
// -- which means kTol would reject a perfectly correct implementation.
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
slm::EncoderBlock make_block(int64_t d_model, int64_t num_heads, int64_t d_ff) {
    slm::EncoderBlock block(d_model, num_heads, d_ff);
    block->to(torch::kFloat64);
    return block;
}

// Same numbers as make_encoder_reference.py: 2 sentences, 3 tokens,
// d_model 4, 2 heads, d_ff 8.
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
torch::Tensor Wff1() {
    return make({-0.75, -0.50, -0.25, 0.00, 0.25, 0.50, 0.75, -0.75,
                 -0.50, -0.25, 0.00, 0.25, 0.50, 0.75, -0.75, -0.50,
                 -0.25, 0.00, 0.25, 0.50, 0.75, -0.75, -0.50, -0.25,
                 0.00, 0.25, 0.50, 0.75, -0.75, -0.50, -0.25, 0.00}, {4, 8});
}
torch::Tensor Bff1() {
    return make({-0.25, -0.125, 0.0, 0.125, 0.25, -0.25, -0.125, 0.0}, {8});
}
torch::Tensor Wff2() {
    return make({-0.50, -0.25, 0.00, 0.25,
                 0.50, -0.50, -0.25, 0.00,
                 0.25, 0.50, -0.50, -0.25,
                 0.00, 0.25, 0.50, -0.50,
                 -0.25, 0.00, 0.25, 0.50,
                 -0.50, -0.25, 0.00, 0.25,
                 0.50, -0.50, -0.25, 0.00,
                 0.25, 0.50, -0.50, -0.25}, {8, 4});
}
torch::Tensor Bff2() { return make({-0.125, 0.0, 0.125, -0.125}, {4}); }
torch::Tensor Gamma1() { return make({1.0, 1.25, 1.5, 1.0}, {4}); }
torch::Tensor Beta1() { return make({-0.125, 0.125, -0.125, 0.125}, {4}); }
torch::Tensor Gamma2() { return make({1.0, 0.875, 0.75, 0.625}, {4}); }
torch::Tensor Beta2() { return make({-0.125, 0.0, 0.125, -0.125}, {4}); }

void set_reference_params(slm::EncoderBlock& block) {
    torch::NoGradGuard no_grad;
    block->attn->w_q.copy_(Wq());
    block->attn->w_k.copy_(Wk());
    block->attn->w_v.copy_(Wv());
    block->attn->w_o.copy_(Wo());
    block->norm1->gamma.copy_(Gamma1());
    block->norm1->beta.copy_(Beta1());
    block->norm2->gamma.copy_(Gamma2());
    block->norm2->beta.copy_(Beta2());
    block->w_ff1.copy_(Wff1());
    block->b_ff1.copy_(Bff1());
    block->w_ff2.copy_(Wff2());
    block->b_ff2.copy_(Bff2());
}

// The attention weights are unchanged by the rest of the block, so these are
// the same numbers that tests/test_multi_head_attention.cpp already checks.
torch::Tensor ReferenceWeightsNoMask() {
    return make({0.37039956, 0.62949152, 0.00010892,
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
                 0.33246697, 0.30434203, 0.36319100}, {2, 2, 3, 3});
}

std::pair<torch::Tensor, torch::Tensor> moments(const torch::Tensor& t) {
    auto mean = t.mean(-1);
    auto var = (t - mean.unsqueeze(-1)).pow(2).mean(-1);
    return {mean, var};
}

void test_parameters_registered() {
    // The block owns 12 parameters: 4 in the attention, 2 in each LayerNorm,
    // and 4 in the MLP. Submodules must be registered or their parameters
    // never reach the optimizer.
    slm::EncoderBlock block(8, 2, 32);
    auto params = block->named_parameters();
    const std::vector<std::pair<std::string, std::vector<int64_t>>> want = {
        {"attn.w_q", {8, 8}}, {"attn.w_k", {8, 8}},
        {"attn.w_v", {8, 8}}, {"attn.w_o", {8, 8}},
        {"norm1.gamma", {8}}, {"norm1.beta", {8}},
        {"norm2.gamma", {8}}, {"norm2.beta", {8}},
        {"w_ff1", {8, 32}}, {"b_ff1", {32}},
        {"w_ff2", {32, 8}}, {"b_ff2", {8}},
    };
    expect(params.size() == want.size(),
           "exactly " + std::to_string(want.size()) + " parameters are registered, got " +
               std::to_string(params.size()));
    for (const auto& [name, shape] : want) {
        expect(params.contains(name), name + " is registered under that name");
        expect(params[name].sizes().vec() == shape, name + " has the right shape");
        expect(params[name].requires_grad(), name + " requires grad");
    }
    // Biases start at zero; the weight matrices do not.
    expect(params["b_ff1"].abs().max().item<double>() == 0.0, "b_ff1 starts at 0");
    expect(params["b_ff2"].abs().max().item<double>() == 0.0, "b_ff2 starts at 0");
    expect(params["w_ff1"].std().item<double>() > 0.0, "w_ff1 is randomly initialized");
    expect(params["w_ff2"].std().item<double>() > 0.0, "w_ff2 is randomly initialized");
}

void test_shapes_and_weights_sum_to_one() {
    // batch 3, 5 tokens, d_model 8, 4 heads, d_ff 32.
    torch::manual_seed(0);
    auto block = make_block(8, 4, 32);
    auto r = block->forward(torch::randn({3, 5, 8}, torch::kFloat64));
    expect(r.output.sizes().vec() == std::vector<int64_t>{3, 5, 8}, "output shape");
    expect(r.weights.sizes().vec() == std::vector<int64_t>{3, 4, 5, 5}, "weights shape");
    expect_close(r.weights.sum(-1), torch::ones({3, 4, 5}, torch::kFloat64),
                 "each row of weights sums to 1");
    expect(torch::isfinite(r.output).all().item<bool>(), "output has no NaN or inf");
}

void test_reference_no_mask() {
    auto block = make_block(4, 2, 8);
    set_reference_params(block);
    auto r = block->forward(X());
    expect_close(r.weights, ReferenceWeightsNoMask(), "weights");
    expect_close(r.output,
                 make({0.21328673, -0.88049594, 1.23877186, -0.63564675,
                       -0.69018077, 1.05896966, -0.86835227, 0.29962464,
                       -1.28836410, 1.30370380, -0.32148770, 0.04295865,
                       -0.94193431, -0.53100104, 1.39962083, -0.29731362,
                       0.89066588, -1.09687739, -0.40621419, 0.46637117,
                       -0.73831769, -1.12466916, 1.05510998, 0.28656703}, {2, 3, 4}),
                 "output");
}

void test_reference_padding_mask() {
    // Sentence 0 has no padding; in sentence 1 the last token is padding.
    // Sentence 0's output must be byte-for-byte what it was without the mask:
    // one sentence's padding may not leak into another's.
    auto block = make_block(4, 2, 8);
    set_reference_params(block);
    auto mask = torch::tensor({0, 0, 0, 0, 0, 1}).to(torch::kBool).reshape({2, 3});
    auto r = block->forward(X(), mask);
    expect_close(r.output,
                 make({0.21328673, -0.88049594, 1.23877186, -0.63564675,
                       -0.69018077, 1.05896966, -0.86835227, 0.29962464,
                       -1.28836410, 1.30370380, -0.32148770, 0.04295865,
                       -1.24942720, -0.10572289, 1.33172184, -0.35231819,
                       0.88225796, -1.24388688, -0.21674441, 0.41874141,
                       -1.03108052, -0.54755799, 1.37320513, -0.20775777}, {2, 3, 4}),
                 "output");
    expect_close(r.output[0], block->forward(X()).output[0],
                 "sentence 0 is unaffected by sentence 1's padding");
}

void test_padding_mask_reaches_the_attention() {
    // The block must hand the mask to the attention unchanged: padded keys get
    // zero weight in every head.
    torch::manual_seed(1);
    auto block = make_block(8, 4, 32);
    auto mask = torch::tensor({0, 0, 0, 0, 0,
                               0, 0, 0, 1, 1,
                               0, 0, 1, 1, 1}).to(torch::kBool).reshape({3, 5});
    auto r = block->forward(torch::randn({3, 5, 8}, torch::kFloat64), mask);
    expect(torch::isfinite(r.output).all().item<bool>(), "output has no NaN or inf");
    for (int64_t b = 0; b < 3; ++b) {
        for (int64_t k = 0; k < 5; ++k) {
            if (!mask[b][k].item<bool>()) continue;
            auto column = r.weights.select(0, b).select(-1, k);
            expect(column.abs().max().item<double>() == 0.0,
                   "sentence " + std::to_string(b) + ", padded key " +
                       std::to_string(k) + " gets zero weight in every head");
        }
    }
}

void test_residual_connections_are_present() {
    // Silence both sublayers and see what is left. With w_o = 0 the attention
    // contributes nothing, and with w_ff2 = b_ff2 = 0 the MLP contributes
    // nothing, so a block with both residuals must collapse to exactly
    //     norm2(norm1(x)).
    // Forget the first residual and you get norm1(0) instead, a constant;
    // forget the second and you get norm2(0). Either is nowhere near.
    //
    // set_reference_params must stay: it is what makes gamma1 non-unit
    // (1, 1.25, 1.5, 1). With the default gamma = 1 the expected norm2(norm1(x))
    // and the buggy norm2(x) come within 3e-06 of each other, barely outside
    // the tolerance, because norm1's output is already normalised. With the
    // reference gamma1 they differ by 0.29.
    auto block = make_block(4, 2, 8);
    set_reference_params(block);
    {
        torch::NoGradGuard no_grad;
        block->attn->w_o.zero_();
        block->w_ff2.zero_();
        block->b_ff2.zero_();
    }
    auto x = X();
    auto want = block->norm2->forward(block->norm1->forward(x));
    expect_close(block->forward(x).output, want, "block collapses to norm2(norm1(x))");
}

void test_mlp_is_applied_per_token() {
    // With the attention silenced, nothing mixes tokens, so a token's output
    // may depend only on that token's own input. This catches an MLP that was
    // flattened across the sequence instead of broadcast over it.
    //
    // Two deliberate choices. It REPLACES a token's values rather than
    // reordering them, because permuting leaves the multiset of tokens
    // unchanged and so any permutation-invariant mixing -- an MLP that pooled
    // mean or sum over the sequence -- would slip through. And it keeps the
    // batch shape identical in both calls, because at batch 1 every
    // batch-mixing reshape degenerates to the identity.
    auto block = make_block(4, 2, 8);
    set_reference_params(block);
    {
        torch::NoGradGuard no_grad;
        block->attn->w_o.zero_();                // silence the attention
    }
    auto x = X();
    auto changed = x.clone();
    changed[0][2].copy_(make({0.75, -1.5, 2.25, -0.5}, {4}));
    // Sentence 0's tokens 0 and 1 are untouched, so their outputs must be too.
    expect_close(block->forward(x).output.select(0, 0).narrow(0, 0, 2),
                 block->forward(changed).output.select(0, 0).narrow(0, 0, 2),
                 "tokens 0 and 1 ignore token 2 once the attention is silenced");
}

void test_attention_actually_mixes_tokens() {
    // The opposite direction, and the one the days 4-6 toy task depends on:
    // with the attention live, a token's output MUST react to the other
    // tokens. "Does the first token appear again later?" is unanswerable
    // otherwise. A block that is wired up correctly but drops the attention
    // output on the floor passes every per-token test above, and then looks
    // like a weak model rather than a bug once it is training on real data.
    auto block = make_block(4, 2, 8);
    set_reference_params(block);
    auto x = X();
    auto changed = x.clone();
    changed[0][2].copy_(make({0.75, -1.5, 2.25, -0.5}, {4}));
    auto moved = (block->forward(x).output[0][0] -
                  block->forward(changed).output[0][0])
                     .abs().max().item<double>();
    // With the reference parameters this is 0.883. Near zero means the
    // attention output never reaches the rest of the block.
    expect(moved > 1e-3, "token 0's output reacts to a change in token 2 (moved by " +
                             std::to_string(moved) + ", want > 1e-3)");
}

void test_padded_slots_cannot_change_real_tokens() {
    // Batching the toy task pads every sentence to the same length, so
    // whatever happens to sit in a padded slot must not be able to change a
    // real token's output -- otherwise a sentence's result would depend on how
    // it was batched. test_reference_padding_mask shows one sentence's padding
    // does not disturb another's; this shows a sentence's own padding does not
    // disturb itself. Sentence 1's last token is the padding, filled here with
    // values far outside the normal range.
    auto block = make_block(4, 2, 8);
    set_reference_params(block);
    auto mask = torch::tensor({0, 0, 0, 0, 0, 1}).to(torch::kBool).reshape({2, 3});
    auto x = X();
    auto junk = x.clone();
    junk[1][2].copy_(make({1000.0, -7.5, 42.0, -1000.0}, {4}));
    auto clean_out = block->forward(x, mask).output;
    auto junk_out = block->forward(junk, mask).output;
    expect(torch::isfinite(junk_out).all().item<bool>(),
           "the garbage does not produce NaN or inf");
    expect_close(clean_out.select(0, 1).narrow(0, 0, 2),
                 junk_out.select(0, 1).narrow(0, 0, 2),
                 "sentence 1's real tokens ignore what is in its padded slot");
    expect_close(clean_out[0], junk_out[0], "sentence 0 is untouched as well");
}

void test_output_is_normalized() {
    // Post-norm means the block ends with a LayerNorm, so with the starting
    // gamma = 1 and beta = 0 every output token has mean 0 and variance 1
    // (to within eps/var -- see kVarTol). A block that forgot the final norm
    // fails outright.
    torch::manual_seed(4);
    auto block = make_block(8, 2, 32);          // norms left at gamma = 1, beta = 0
    auto r = block->forward(torch::randn({3, 5, 8}, torch::kFloat64) * 9.0 + 20.0);
    auto [mean, var] = moments(r.output);
    expect_close(mean, torch::zeros({3, 5}, torch::kFloat64), "each token has mean 0");
    expect_close(var, torch::ones({3, 5}, torch::kFloat64), "each token has variance 1",
                 kVarTol);
}

void test_blocks_stack() {
    // The whole point of keeping the shape: block 2 is another EncoderBlock
    // with its own weights, fed the output of block 1.
    torch::manual_seed(5);
    auto block1 = make_block(8, 4, 32);
    auto block2 = make_block(8, 4, 32);
    auto x = torch::randn({2, 6, 8}, torch::kFloat64);
    auto mask = torch::zeros({2, 6}, torch::kBool);
    mask[1][5] = true;
    auto r = block2->forward(block1->forward(x, mask).output, mask);
    expect(r.output.sizes().vec() == std::vector<int64_t>{2, 6, 8}, "stacked output shape");
    expect(torch::isfinite(r.output).all().item<bool>(), "stacked output is finite");
    expect(!block1->w_ff1.equal(block2->w_ff1), "the two blocks have their own weights");
}

void test_gradients_flow() {
    // Every one of the 12 parameters must receive a gradient, or that part of
    // the block is silently not learning.
    torch::manual_seed(6);
    auto block = make_block(8, 2, 32);
    auto x = torch::randn({2, 3, 8}, torch::kFloat64).requires_grad_(true);
    // A lopsided loss, so no parameter's gradient cancels out by symmetry.
    // Starting at 1 rather than 0 keeps every output channel weighted.
    (block->forward(x).output * torch::arange(1, 9, torch::kFloat64))
        .pow(2).sum().backward();
    expect(x.grad().defined() && x.grad().abs().sum().item<double>() > 0.0,
           "x receives a non-zero gradient");
    for (const auto& pair : block->named_parameters()) {
        const auto& grad = pair.value().grad();
        expect(grad.defined() && grad.abs().sum().item<double>() > 0.0,
               pair.key() + " receives a non-zero gradient");
    }
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"12 parameters registered, submodules included", test_parameters_registered},
        {"shapes and attention rows sum to 1", test_shapes_and_weights_sum_to_one},
        {"reference values, no mask", test_reference_no_mask},
        {"reference values, per-sentence padding mask", test_reference_padding_mask},
        {"padding mask reaches the attention", test_padding_mask_reaches_the_attention},
        {"both residual connections are present", test_residual_connections_are_present},
        {"MLP is applied to each token on its own", test_mlp_is_applied_per_token},
        {"attention actually mixes tokens", test_attention_actually_mixes_tokens},
        {"padded slots cannot change real tokens",
         test_padded_slots_cannot_change_real_tokens},
        {"output is normalised (post-norm)", test_output_is_normalized},
        {"blocks stack", test_blocks_stack},
        {"gradients flow to all 12 parameters", test_gradients_flow},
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
