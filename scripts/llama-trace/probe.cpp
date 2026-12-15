#include "llama.h"
#include "observe.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::cerr << "Usage: rune-llama-trace <engine-dir> <model.gguf> <gpu-layers> <prompt>\n";
        return 2;
    }

    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.lazy_mode = LLAMA_LAZY_MODE_ON;
    model_params.n_gpu_layers = std::atoi(argv[3]);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[2], model_params), llama_model_free);
    if (!model) {
        return 3;
    }

    rune_trace::Capture capture(llama_model_n_layer(model.get()));
    auto params = llama_context_default_params();
    params.n_ctx = 32768;
    params.n_batch = 128;
    params.n_ubatch = 128;
    params.type_k = GGML_TYPE_Q8_0;
    params.type_v = GGML_TYPE_Q8_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.cb_eval = rune_trace::Capture::callback;
    params.cb_eval_user_data = &capture;
    if (model_params.n_gpu_layers == 0) {
        params.offload_kqv = false;
        params.op_offload = false;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), params), llama_free);
    if (!context) {
        return 4;
    }

    const auto * vocab = llama_model_get_vocab(model.get());
    const std::string prompt(argv[4]);
    std::vector<llama_token> tokens(params.n_batch);
    const int n_prompt = llama_tokenize(vocab, prompt.c_str(), int(prompt.size()), tokens.data(), int(tokens.size()), true, false);
    if (n_prompt <= 0 || llama_decode(context.get(), llama_batch_get_one(tokens.data(), n_prompt))) {
        return 5;
    }

    const auto * logits = llama_get_logits_ith(context.get(), -1);
    if (!logits) {
        return 6;
    }
    auto next = llama_token(std::max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits);
    capture.begin();
    if (llama_decode(context.get(), llama_batch_get_one(&next, 1))) {
        return 7;
    }

    auto result = capture.finish(next, n_prompt, llama_n_ctx(context.get()));
    if (result["layers"].empty()) {
        std::cerr << "No matching graph nodes were evaluated.\n";
        return 8;
    }
    std::cout << result.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
}
