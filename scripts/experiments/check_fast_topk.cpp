#include "fast_topk.h"
#include "fast_logits.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

static void require(bool condition) {
    if (!condition) throw std::runtime_error("top-k invariant failed");
}

static void baseline(llama_token_data_array * values, int k) {
    if (k <= 0) return;
    k = std::min(static_cast<size_t>(k), values->size);
    if (!values->sorted) {
        std::partial_sort(values->data, values->data + k, values->data + values->size,
            [](const auto & a, const auto & b) { return a.logit > b.logit; });
        values->sorted = true;
    }
    values->size = k;
}

__attribute__((noinline)) static void scalar_fill(llama_token_data * out, const float * scores, int n) {
    for (int i = 0; i < n; ++i) out[i] = {i, scores[i], 0.0f};
}

int main(int argc, char ** argv) {
    std::mt19937 rng(72141);
    std::normal_distribution<float> normal;
    size_t checks = 0;
    for (int n : {0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 151936, 248320}) {
        std::vector<float> scores(n + 1);
        for (auto & score : scores) {
            const uint32_t bits = rng();
            std::memcpy(&score, &bits, 4);
        }
        std::vector<llama_token_data> a(n + 1), b(n + 1);
        scalar_fill(a.data() + 1, scores.data() + 1, n);
        marathon_logits_fill(b.data() + 1, scores.data() + 1, n);
        require(std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
        ++checks;
    }
    for (size_t n : {0, 1, 3, 4, 5, 19, 20, 21, 127, 128, 129, 1009, 151936, 248320}) {
        for (int k : {1, 2, 3, 4, 20, 40, 128}) {
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<llama_token_data> input(n);
                for (size_t i = 0; i < n; ++i) {
                    float logit = normal(rng);
                    if (mode == 1) logit = static_cast<int>(i % 7);
                    if (mode == 2) logit = i % 17 ? -INFINITY : logit;
                    if (mode == 3) logit = static_cast<float>(i);
                    if (mode == 4) logit = -static_cast<float>(i);
                    input[i] = {static_cast<int>(i), logit, static_cast<float>(i % 101) / 101};
                }
                if (n && mode == 2) input[0].logit = INFINITY;
                for (bool sorted : {false, true}) {
                    if (sorted) std::sort(input.begin(), input.end(), [](auto a, auto b) { return a.logit > b.logit; });
                    auto a = input, b = input;
                    llama_token_data_array x{a.data(), n, -1, sorted}, y{b.data(), n, -1, sorted};
                    baseline(&x, k); marathon_topk(&y, k);
                    require(x.size == y.size && x.sorted == y.sorted && y.selected == -1);
                    for (size_t i = 0; i < x.size; ++i) require(a[i].logit == b[i].logit);
                    std::sort(a.begin(), a.end(), [](auto l, auto r) { return l.id < r.id; });
                    std::sort(b.begin(), b.end(), [](auto l, auto r) { return l.id < r.id; });
                    for (size_t i = 0; i < n; ++i) require(std::memcmp(&a[i], &b[i], sizeof(a[i])) == 0);
                    ++checks;
                }
            }
        }
    }
    std::printf("{\"correctness_checks\":%zu}\n", checks);
    {
        std::vector<float> scores(248320);
        for (auto & score : scores) score = normal(rng);
        std::vector<llama_token_data> output(scores.size());
        double elapsed[2]{};
        for (int rep = 0; rep < 1000; ++rep) {
            for (int j = 0; j < 2; ++j) {
                int variant = (rep + j) % 2;
                auto start = std::chrono::steady_clock::now();
                if (variant) marathon_logits_fill(output.data(), scores.data(), scores.size());
                else scalar_fill(output.data(), scores.data(), scores.size());
                elapsed[variant] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                require(output.back().logit == scores.back());
            }
        }
        std::printf("{\"logits_fill_baseline_us\":%.3f,\"logits_fill_candidate_us\":%.3f}\n", elapsed[0]/1000, elapsed[1]/1000);
    }
    if (argc > 1 && std::strcmp(argv[1], "--runtime") == 0) {
        void * lib = dlopen("/app/libllama.so.0.3.0", RTLD_NOW | RTLD_GLOBAL);
        if (!lib) throw std::runtime_error(dlerror());
        auto init = reinterpret_cast<llama_sampler * (*)(int32_t)>(dlsym(RTLD_DEFAULT, "llama_sampler_init_top_k"));
        auto original_init = reinterpret_cast<llama_sampler * (*)(int32_t)>(dlsym(lib, "llama_sampler_init_top_k"));
        auto init_temp = reinterpret_cast<llama_sampler * (*)(float)>(dlsym(lib, "llama_sampler_init_temp"));
        auto init_top_p = reinterpret_cast<llama_sampler * (*)(float, size_t)>(dlsym(lib, "llama_sampler_init_top_p"));
        auto copy = reinterpret_cast<void (*)(const llama_sampler *, llama_sampler *)>(dlsym(lib, "llama_sampler_copy"));
        auto clone = reinterpret_cast<llama_sampler * (*)(const llama_sampler *)>(dlsym(lib, "llama_sampler_clone"));
        auto free_sampler = reinterpret_cast<void (*)(llama_sampler *)>(dlsym(lib, "llama_sampler_free"));
        require(init && original_init && init_temp && init_top_p && copy && clone && free_sampler);
        for (int k : {0, 1, 20, 40, 128, 129}) {
            auto * s = init(k);
            auto * c = clone(s);
            require(s->iface == c->iface);
            copy(s, c);
            std::vector<llama_token_data> data(1000);
            for (size_t i = 0; i < data.size(); ++i) data[i] = {static_cast<int>(i), normal(rng), 0};
            auto expected = data;
            llama_token_data_array actual{data.data(), data.size(), -1, false};
            llama_token_data_array reference{expected.data(), expected.size(), -1, false};
            baseline(&reference, k); c->iface->apply(c, &actual);
            require(actual.size == reference.size);
            for (size_t i = 0; i < actual.size; ++i) require(actual.data[i].logit == reference.data[i].logit);
            free_sampler(c); free_sampler(s);
        }
        std::puts("{\"runtime_lifecycle_checks\":6}");
        int chains = 0;
        for (int k : {10, 20, 40, 128, 129}) {
            for (float temperature : {0.0f, 0.7f, 1.0f}) {
                auto * original = original_init(k);
                auto * candidate = init(k);
                require(original->iface->backend_init == candidate->iface->backend_init);
                require(original->iface->backend_apply == candidate->iface->backend_apply);
                require(original->iface->copy_state == candidate->iface->copy_state);
                std::vector<llama_token_data> a(248320);
                for (size_t i = 0; i < a.size(); ++i) a[i] = {static_cast<int>(i), normal(rng), 0};
                auto b = a;
                llama_token_data_array x{a.data(), a.size(), -1, false}, y{b.data(), b.size(), -1, false};
                original->iface->apply(original, &x); candidate->iface->apply(candidate, &y);
                auto * temp = init_temp(temperature);
                auto * nucleus = init_top_p(.95f, 1);
                temp->iface->apply(temp, &x); temp->iface->apply(temp, &y);
                nucleus->iface->apply(nucleus, &x); nucleus->iface->apply(nucleus, &y);
                require(x.size == y.size);
                for (size_t i = 0; i < x.size; ++i) require(a[i].logit == b[i].logit && a[i].p == b[i].p);
                free_sampler(nucleus); free_sampler(temp); free_sampler(candidate); free_sampler(original);
                ++chains;
            }
        }
        std::printf("{\"runtime_sampling_chain_checks\":%d}\n", chains);
    }
    for (int k : {20, 40, 128}) {
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<llama_token_data> input(248320), scratch;
            for (size_t i = 0; i < input.size(); ++i) {
                float value = normal(rng);
                if (mode == 1) value = i % 100 ? -INFINITY : value;
                if (mode == 2) value = static_cast<float>(i);
                input[i] = {static_cast<int>(i), value, 0};
            }
            double elapsed[2]{};
            for (int rep = 0; rep < 120; ++rep) {
                for (int j = 0; j < 2; ++j) {
                    int variant = (rep + j) % 2;
                    scratch = input;
                    llama_token_data_array values{scratch.data(), scratch.size(), -1, false};
                    auto start = std::chrono::steady_clock::now();
                    if (variant) marathon_topk(&values, k); else baseline(&values, k);
                    elapsed[variant] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    require(values.size == static_cast<size_t>(k));
                }
            }
            std::printf("{\"k\":%d,\"mode\":%d,\"baseline_us\":%.3f,\"candidate_us\":%.3f}\n", k, mode, elapsed[0]/120, elapsed[1]/120);
        }
    }
}
