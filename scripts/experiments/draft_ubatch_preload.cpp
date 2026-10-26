// Diagnostic shim for the pinned Marathon runtime ABI. Not a production plugin.
#include "llama.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

static_assert(offsetof(llama_context_params, n_ubatch) == 8);
static_assert(sizeof(llama_context_params) == 160);

extern "C" llama_context * llama_init_from_model(llama_model * model, llama_context_params params) {
    using init_fn = llama_context * (*)(llama_model *, llama_context_params);
    static auto original = reinterpret_cast<init_fn>(dlsym(RTLD_NEXT, "llama_init_from_model"));
    if (!original) {
        std::fputs("draft-ubatch: original initialization symbol unavailable\n", stderr);
        std::abort();
    }
    const char * setting = std::getenv("MARATHON_DFLASH_UBATCH");
    char architecture[64] = {};
    llama_model_meta_val_str(model, "general.architecture", architecture, sizeof(architecture));
    if (setting && std::strcmp(architecture, "dflash") == 0) {
        char * end = nullptr;
        const auto requested = std::strtoul(setting, &end, 10);
        if (!*setting || *end || requested < 16 || requested > params.n_batch || requested < params.n_outputs_max) {
            std::fputs("draft-ubatch: invalid or undersized draft microbatch\n", stderr);
            std::abort();
        }
        if (requested < params.n_ubatch) {
            std::fprintf(stderr, "draft-ubatch: dflash microbatch %u -> %lu; target unchanged\n", params.n_ubatch, requested);
            params.n_ubatch = static_cast<uint32_t>(requested);
        }
    }
    return original(model, params);
}
