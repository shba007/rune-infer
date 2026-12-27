import { copyFile, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

// Apply to a fresh, local checkout of Unsloth's b13171-mix-ed41b12 source.
const source = Bun.argv[2];
if (!source) throw new Error('Usage: bun scripts/llama-trace/instrument.ts <llama.cpp-source>');
const server = join(source, 'tools', 'server');
const tag = 'RUNE_LLAMA_MODEL_TRACE';
const file = async (path: string) => {
  let text = (await readFile(path, 'utf8')).replaceAll('\r\n', '\n');
  return {
    replace(before: string, after: string) {
      if (text.split(before).length !== 2) throw new Error(`Expected one match in ${path}: ${before}`);
      text = text.replace(before, after);
    },
    write: () => writeFile(path, text),
  };
};

const context = await file(join(server, 'server-context.cpp'));
const task = await file(join(server, 'server-task.h'));
const response = await file(join(server, 'server-task.cpp'));
const vocabPath = join(source, 'src', 'llama-vocab.cpp');
const vocab = await file(vocabPath);
// The public mix-tag archive can lack ggml-org/llama.cpp#33626's tokenizer case.
if (!(await readFile(vocabPath, 'utf8')).includes('tokenizer_pre == "qwen4"')) {
  const qwen35 = '                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n                clean_spaces = false;';
  vocab.replace(qwen35, qwen35 + `
            } else if (tokenizer_pre == "qwen4") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                ignore_merges = true;
                clean_spaces = false;`);
}

context.replace('struct server_context_impl {', 'struct server_context_impl {\n    int rune_trace_task = -1;\n    json rune_snapshot;\n    std::unique_ptr<rune_trace::Capture> rune_capture;\n    std::unique_ptr<rune_trace::Encoder> rune_encoder;');
context.replace('#include "server-context.h"', '#include "server-context.h"\n#include "rune-observe.h"\n#include <cstdlib>');
context.replace('        llama_init = common_init_from_params(params_base);', `        const auto * trace_setting = std::getenv("${tag}");
        if (trace_setting && std::string_view(trace_setting) == "1" && params_base.n_parallel == 1) {
            rune_capture = std::make_unique<rune_trace::Capture>(0, 16);
            params_base.cb_eval = rune_trace::Capture::callback;
            params_base.cb_eval_user_data = rune_capture.get();
        }
        llama_init = common_init_from_params(params_base);`);
context.replace('            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);', `            if (rune_capture) {
                rune_encoder = std::make_unique<rune_trace::Encoder>();
                mparams.cb_eval = rune_trace::Encoder::callback;
                mparams.cb_eval_user_data = rune_encoder.get();
            }
            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);`);
// Media is encoded before the batch below is known, so the encoder is armed with the request.
context.replace('    bool launch_slot_with_task(server_slot & slot, server_task && task) {', `    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        if (rune_encoder) {
            rune_encoder->begin();
        }`);
context.replace('        int ret = 0;\n        bool spec_ok = true;\n        queue_tasks.yield_to_queue([&]() {', `        const auto & observed = batch.tokens[off + batch.view.size() - 1];
        const auto * task = !slots.empty() && slots.front().task ? slots.front().task.get() : nullptr;
        const bool trace_batch = rune_capture && !spec && task && task->type == SERVER_TASK_TYPE_COMPLETION
            && observed.output && observed.i_embd < 0 && rune_trace_task != task->id;
        if (trace_batch) {
            rune_capture->begin(batch.view.size(), llama_model_n_layer(model_tgt));
        }

        int ret = 0;
        bool spec_ok = true;
        queue_tasks.yield_to_queue([&]() {`);
context.replace('        if (ret != 0) {\n            {\n                std::string err;', `        if (trace_batch) {
            auto captured = rune_capture->finish(observed.token, observed.pos[0], llama_n_ctx(ctx_tgt));
            if (ret == 0 && !captured["layers"].empty()) {
                rune_trace_task = task->id;
                if (captured.contains("head")) {
                    for (auto & token : captured["head"]["tokens"]) {
                        token["text"] = common_token_to_piece(ctx_tgt, token["id"].get<llama_token>(), true);
                    }
                }
                if (rune_encoder) {
                    auto media = rune_encoder->finish();
                    if (!media.is_null()) {
                        captured["encoder"] = std::move(media);
                    }
                }
                // A token can hold half a character, which JSON cannot.
                rune_snapshot = json::parse(captured.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
            }
        }

        if (ret != 0) {
            {
                std::string err;`);
context.replace('        auto res = std::make_unique<server_task_result_cmpl_final>();\n\n        res->id      = slot.task->id;', `        auto res = std::make_unique<server_task_result_cmpl_final>();
        if (slot.task->id == rune_trace_task) {
            res->rune_model_trace = std::move(rune_snapshot);
        }

        res->id      = slot.task->id;`);
task.replace('struct server_task_result_cmpl_final : server_task_result {', 'struct server_task_result_cmpl_final : server_task_result {\n    json rune_model_trace;');
response.replace('    return res;\n}\n\njson server_task_result_cmpl_final::to_json_oaicompat_chat_stream()', `    if (!rune_model_trace.is_null()) {
        res["rune_model_trace"] = rune_model_trace;
    }
    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream()`);
response.replace('    return deltas;\n}\n\njson server_task_result_cmpl_final::to_json_oaicompat_resp()', `    if (!rune_model_trace.is_null()) {
        deltas.back()["rune_model_trace"] = rune_model_trace;
    }
    return deltas;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp()`);
await copyFile(join(import.meta.dir, 'observe.h'), join(server, 'rune-observe.h'));
await Promise.all([context.write(), task.write(), response.write(), vocab.write()]);
