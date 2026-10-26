// Experimental adapter for the pinned Marathon runtime, using its public sampler ABI.
#include "fast_topk.h"
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>

static_assert(sizeof(llama_token_data) == 12);
static_assert(offsetof(llama_token_data, logit) == 4);
static_assert(sizeof(llama_sampler_i) == 96);

namespace {
struct Interface {
    llama_sampler_i callbacks;
    int k;
    std::once_flag initialized;
};
std::array<Interface, 129> interfaces{};

void apply(llama_sampler * sampler, llama_token_data_array * values) {
    const auto * entry = reinterpret_cast<const Interface *>(sampler->iface);
    marathon_topk(values, entry->k);
}

llama_sampler * clone(const llama_sampler * sampler) {
    const auto * entry = reinterpret_cast<const Interface *>(sampler->iface);
    return llama_sampler_init_top_k(entry->k);
}
}

extern "C" llama_sampler * llama_sampler_init_top_k(int32_t k) {
    using Init = llama_sampler * (*)(int32_t);
    static auto original = reinterpret_cast<Init>(dlsym(RTLD_NEXT, "llama_sampler_init_top_k"));
    if (!original) {
        std::fputs("fast-topk: pinned sampler symbol missing\n", stderr);
        std::abort();
    }
    auto * sampler = original(k);
    if (k > 0 && k <= 128) {
        auto & entry = interfaces[k];
        std::call_once(entry.initialized, [&] {
            entry.callbacks = *sampler->iface;
            entry.callbacks.apply = apply;
            entry.callbacks.clone = clone;
            entry.k = k;
            std::fprintf(stderr, "fast-topk: CPU top-%d filter active; backend callbacks preserved\n", k);
        });
        sampler->iface = &entry.callbacks;
    }
    return sampler;
}
