#include "bert/classifier/classifier_head.h"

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

void test_pool_batch() {
    auto encoded = torch::tensor({{{1.f, 2.f}, {3.f, 4.f}, {5.f, 6.f}},
                                  {{7.f, 8.f}, {9.f, 0.f}, {-1.f, -2.f}}});
    auto expected = torch::tensor({{1.f, 2.f}, {7.f, 8.f}});
    expect(slm::cls_pool(encoded).equal(expected), "expected one CLS vector per sentence");
}

void test_pool_singleton() {
    auto encoded = torch::tensor({{{1.5, -2.0, 3.0}}}, torch::kFloat64);
    auto pooled = slm::cls_pool(encoded);
    expect(pooled.scalar_type() == torch::kFloat64, "pooling changed the dtype");
    expect(pooled.equal(torch::tensor({{1.5, -2.0, 3.0}}, torch::kFloat64)),
           "expected shape [1, 3] with the original values");
}

void test_pool_gradient() {
    auto encoded = torch::zeros({2, 3, 2}).requires_grad_(true);
    slm::cls_pool(encoded).backward(torch::tensor({{1.f, 2.f}, {-3.f, 4.f}}));
    auto expected = torch::tensor({{{1.f, 2.f}, {0.f, 0.f}, {0.f, 0.f}},
                                   {{-3.f, 4.f}, {0.f, 0.f}, {0.f, 0.f}}});
    expect(encoded.grad().defined() && encoded.grad().equal(expected),
           "only the final CLS vectors should receive gradients directly from pooling");
}

void test_parameters() {
    slm::ClassifierHead head(64, 2);
    auto params = head->named_parameters();
    expect(params.size() == 2 && params.contains("weight") && params.contains("bias"),
           "expected two registered parameters named weight and bias");
    expect(params["weight"].is_same(head->weight) && params["bias"].is_same(head->bias),
           "members must match the registered tensors");
    expect(head->weight.requires_grad() && head->bias.requires_grad(), "both must be trainable");
    expect(head->weight.sizes() == torch::IntArrayRef({64, 2}), "expected weight [64, 2]");
    expect(head->bias.sizes() == torch::IntArrayRef({2}), "expected bias [2]");
}

void test_initialization() {
    torch::manual_seed(42);
    slm::ClassifierHead first(64, 2);
    slm::ClassifierHead second(64, 2);
    expect(first->bias.equal(torch::zeros({2})), "bias should start at zero");
    expect(torch::isfinite(first->weight).all().item<bool>(), "weights must be finite");
    expect(!first->weight.equal(second->weight), "expected independent random weights");
}

slm::ClassifierHead reference_head() {
    slm::ClassifierHead head(3, 2);
    head->to(torch::kFloat64);
    torch::NoGradGuard guard;
    head->weight.copy_(torch::tensor({{1., 2.}, {-1., 0.}, {2., -1.}}, torch::kFloat64));
    head->bias.copy_(torch::tensor({0.5, -0.5}, torch::kFloat64));
    return head;
}

torch::Tensor reference_input() {
    return torch::tensor({{1., 2., 3.}, {-2., 1., 0.}}, torch::kFloat64);
}

void test_logits() {
    auto head = reference_head();
    auto scores = head->forward(reference_input());
    auto expected = torch::tensor({{5.5, -1.5}, {-2.5, -4.5}}, torch::kFloat64);
    expect(scores.scalar_type() == torch::kFloat64, "expected float64 scores");
    expect(scores.equal(expected), "expected raw class scores for both sentences");
}

void test_three_classes() {
    slm::ClassifierHead head(5, 3);
    auto scores = head->forward(torch::ones({1, 5}));
    expect(scores.sizes() == torch::IntArrayRef({1, 3}), "expected [1, 3] for one headline");
    expect(scores.scalar_type() == torch::kFloat32, "expected float32 scores");
    expect(torch::isfinite(scores).all().item<bool>(), "scores must be finite");
}

void test_head_gradients() {
    auto head = reference_head();
    auto pooled = reference_input().requires_grad_(true);
    head->forward(pooled).backward(torch::tensor({{1., 2.}, {3., -1.}}, torch::kFloat64));
    auto input_grad = torch::tensor({{5., -1., 0.}, {1., -3., 7.}}, torch::kFloat64);
    auto weight_grad = torch::tensor({{-5., 4.}, {5., 3.}, {3., 6.}}, torch::kFloat64);
    auto bias_grad = torch::tensor({4., 1.}, torch::kFloat64);
    expect(pooled.grad().defined() && pooled.grad().equal(input_grad), "wrong input gradient");
    expect(head->weight.grad().defined() && head->weight.grad().equal(weight_grad),
           "wrong weight gradient");
    expect(head->bias.grad().defined() && head->bias.grad().equal(bias_grad),
           "wrong bias gradient");
}

void test_toy_batch() {
    slm::ClassifierHead head(64, 2);
    auto encoded = torch::randn({3, 6, 64}).requires_grad_(true);
    auto scores = head->forward(slm::cls_pool(encoded));
    expect(scores.sizes() == torch::IntArrayRef({3, 2}), "expected two scores per sentence");
    auto labels = torch::tensor({0, 1, 1}, torch::kInt64);
    auto loss = torch::nn::functional::cross_entropy(scores, labels);
    expect(torch::isfinite(loss).item<bool>(), "loss must be finite");
    loss.backward();
    expect(encoded.grad().defined() && encoded.grad().abs().sum().item<float>() > 0,
           "loss gradient must reach the encoder output");
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"CLS pooling across sentences", test_pool_batch},
        {"one sentence with one token", test_pool_singleton},
        {"pooling gradients", test_pool_gradient},
        {"registered head parameters", test_parameters},
        {"initial weight and bias", test_initialization},
        {"reference logits", test_logits},
        {"three-class headline shape", test_three_classes},
        {"input, weight and bias gradients", test_head_gradients},
        {"toy batch through pooling, head and loss", test_toy_batch},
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
