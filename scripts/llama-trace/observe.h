#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace rune_trace {

// The first values of one tensor, for the last token it holds.
struct Sample {
    std::string tensor;
    int64_t width = 0;
    std::vector<float> values;
};

// Five digits are plenty to draw, and keep the snapshot within its size limit.
inline nlohmann::ordered_json rounded(const std::vector<float> & values) {
    auto result = nlohmann::ordered_json::array();
    for (const float value : values) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.5g", double(value));
        result.push_back(std::strtod(text, nullptr));
    }
    return result;
}

inline nlohmann::ordered_json described(const Sample & sample) {
    return {{"tensor", sample.tensor}, {"width", sample.width}, {"values", rounded(sample.values)}};
}

template<typename T>
std::vector<T> read(const ggml_tensor * tensor, int64_t count, size_t offset) {
    std::vector<T> values(count);
    ggml_backend_tensor_get(tensor, values.data(), offset, values.size() * sizeof(T));
    return values;
}

// Splits "ffn_out-12" into its kind and layer. Tensors outside the layers have no number: -1.
inline std::pair<std::string_view, int> parse(const ggml_tensor * tensor) {
    const std::string_view name(ggml_get_name(tensor));
    const auto dash = name.rfind('-');
    int index = -1;
    if (dash != std::string_view::npos) {
        const auto parsed = std::from_chars(name.data() + dash + 1, name.data() + name.size(), index);
        if (parsed.ec == std::errc() && parsed.ptr == name.data() + name.size() && index >= 0) {
            return {name.substr(0, dash), index};
        }
    }
    return {name, -1};
}

struct Layer {
    Sample activation;
    Sample attention;
    unsigned attention_stage = 0;
    std::vector<int32_t> experts;
    std::vector<float> weights;
    unsigned weight_stage = 0;
    std::vector<float> router_matrix;
    std::array<int64_t, 2> router_shape{};
};

// One bounded snapshot from one forward pass. The caller owns sequencing and
// only arms the callback for a batch whose request and token are known.
class Capture {
public:
    explicit Capture(int layers, int width = 128) : layer_count(layers), sample_width(width) {}

    // `count` is the model's layer count, where it was not known at construction.
    void begin(int tokens = 1, int count = 0) {
        if (count > 0) {
            layer_count = count;
        }
        token_count = tokens;
        layers.clear();
        embedding = {};
        norm = {};
        head.clear();
        armed = true;
    }

    nlohmann::ordered_json finish(int token_id, int token_position, int context_size) {
        armed = false;
        auto result = nlohmann::ordered_json::array();
        for (const auto & [index, value] : layers) {
            nlohmann::ordered_json layer = {{"layer", index + 1}};
            if (!value.attention.values.empty()) {
                layer["attention"] = described(value.attention);
            }
            if (!value.activation.values.empty()) {
                layer["activation"] = described(value.activation);
            }
            if (!value.experts.empty()) {
                layer["expert_ids"] = value.experts;
                if (value.weights.size() == value.experts.size()) {
                    layer["expert_weights"] = rounded(value.weights);
                }
            }
            if (!value.router_matrix.empty()) {
                layer["matrix"] = {
                    {"tensor", "ffn_gate_inp.weight"}, {"shape", value.router_shape},
                    {"rows", matrix_rows}, {"columns", matrix_columns},
                    {"values", rounded(value.router_matrix)},
                };
            }
            result.push_back(std::move(layer));
        }
        nlohmann::ordered_json snapshot = {
            {"version", 1}, {"engine", "llama.cpp"}, {"layer_count", layer_count},
            {"token_id", token_id}, {"token_position", token_position},
            {"context_size", context_size}, {"layers", std::move(result)},
        };
        if (!embedding.values.empty()) {
            snapshot["embedding"] = described(embedding);
        }
        if (!norm.values.empty()) {
            snapshot["norm"] = described(norm);
        }
        if (!head.empty()) {
            snapshot["head"] = likeliest();
        }
        return snapshot;
    }

    static bool callback(ggml_tensor * tensor, bool ask, void * data) {
        return static_cast<Capture *>(data)->observe(tensor, ask);
    }

private:
    int token_count = 0;
    static constexpr int max_experts = 32;
    static constexpr int matrix_rows = 4;
    static constexpr int matrix_columns = 8;
    static constexpr int head_tokens = 8;

    bool armed = false;
    int layer_count;
    int sample_width;
    std::map<int, Layer> layers;
    Sample embedding;
    Sample norm;
    std::vector<float> head;

    // One row a token, or only the row that is asked for.
    bool rows(const ggml_tensor * tensor) const {
        return tensor->type == GGML_TYPE_F32 && tensor->nb[0] == sizeof(float) && tensor->ne[0] > 0 &&
            (tensor->ne[1] == 1 || tensor->ne[1] == token_count) && tensor->ne[2] == 1 && tensor->ne[3] == 1;
    }

    Sample sample(const ggml_tensor * tensor, std::string_view kind) const {
        return {std::string(kind), tensor->ne[0],
            read<float>(tensor, std::min<int64_t>(sample_width, tensor->ne[0]), (tensor->ne[1] - 1) * tensor->nb[1])};
    }

    // The tokens the model finds likeliest, before any sampling setting is applied.
    nlohmann::ordered_json likeliest() const {
        const float top = *std::max_element(head.begin(), head.end());
        double sum = 0;
        for (const float value : head) {
            sum += std::exp(double(value) - top);
        }
        std::vector<int> order(head.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = int(i);
        }
        const auto kept = std::min<size_t>(head_tokens, order.size());
        std::partial_sort(order.begin(), order.begin() + kept, order.end(), [&](int a, int b) { return head[a] > head[b]; });
        auto tokens = nlohmann::ordered_json::array();
        for (size_t i = 0; i < kept; ++i) {
            tokens.push_back({{"id", order[i]}, {"probability", rounded({float(std::exp(double(head[order[i]]) - top) / sum)})[0]}});
        }
        return {{"tensor", "result_output"}, {"vocabulary", head.size()}, {"tokens", std::move(tokens)}};
    }

    bool observe_outside(ggml_tensor * tensor, std::string_view kind, bool ask) {
        // The last of these is what enters the first layer.
        const bool is_embedding = kind == "embd" || kind == "inp_embd" || kind == "inp_scaled" || kind == "model.input_embed";
        if ((!is_embedding && kind != "result_norm" && kind != "result_output") || !rows(tensor)) {
            return !ask;
        }
        if (!ask) {
            if (kind == "result_output") {
                head = read<float>(tensor, tensor->ne[0], (tensor->ne[1] - 1) * tensor->nb[1]);
            } else {
                (is_embedding ? embedding : norm) = sample(tensor, kind);
            }
        }
        return true;
    }

    bool observe(ggml_tensor * tensor, bool ask) {
        if (!armed) {
            return !ask;
        }
        const auto [kind, index] = parse(tensor);
        if (index < 0) {
            return observe_outside(tensor, kind, ask);
        }
        if (index >= layer_count) {
            return !ask;
        }
        // Some expert models name only the experts' sum.
        if ((kind == "ffn_out" || kind == "ffn_moe_out") && rows(tensor)) {
            if (!ask) {
                layers[index].activation = sample(tensor, kind);
            }
            return true;
        }
        // The heads' joined result, or what the layer adds to the stream where the model names it.
        const unsigned attention_stage = kind == "attn_output" || kind == "linear_attn_out" ? 3
            : kind == "attn_out" ? 2 : kind == "kqv_out" ? 1 : 0;
        if (attention_stage && rows(tensor)) {
            if (!ask) {
                auto & layer = layers[index];
                if (attention_stage >= layer.attention_stage) {
                    layer.attention_stage = attention_stage;
                    layer.attention = sample(tensor, kind);
                }
            }
            return true;
        }
        if (kind == "ffn_moe_topk" && tensor->type == GGML_TYPE_I32 &&
                tensor->nb[0] == sizeof(int32_t) && tensor->ne[0] > 0 && tensor->ne[0] <= max_experts &&
                (tensor->ne[1] == 1 || tensor->ne[1] == token_count) && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
            if (!ask) {
                layers[index].experts = read<int32_t>(tensor, tensor->ne[0], (tensor->ne[1] - 1) * tensor->nb[1]);
            }
            return true;
        }
        // Inspect a small real router-weight patch where it fits the trace budget.
        if (kind == "ffn_moe_logits" && (index == 0 || index == layer_count / 2 - 1 || index == layer_count - 1)
                && tensor->op == GGML_OP_MUL_MAT && tensor->src[0]) {
            const auto * weights = tensor->src[0];
            const std::string_view weight_name(ggml_get_name(weights));
            constexpr std::string_view suffix = ".ffn_gate_inp.weight";
            if (weights->type == GGML_TYPE_F32 && weights->buffer && weights->nb[0] == sizeof(float)
                    && weight_name.size() >= suffix.size() && weight_name.substr(weight_name.size() - suffix.size()) == suffix
                    && weights->ne[0] >= matrix_columns && weights->ne[1] >= matrix_rows) {
                if (!ask) {
                    auto & layer = layers[index];
                    layer.router_shape = {weights->ne[1], weights->ne[0]};
                    layer.router_matrix.clear();
                    for (int row = 0; row < matrix_rows; ++row) {
                        const auto values = read<float>(weights, matrix_columns, row * weights->nb[1]);
                        layer.router_matrix.insert(layer.router_matrix.end(), values.begin(), values.end());
                    }
                }
                return true;
            }
        }
        const unsigned weight_stage = kind == "ffn_moe_weights_scaled" ? 4
            : kind == "ffn_moe_weights_norm" ? 3 : kind == "ffn_moe_weights_softmax" ? 2
            : kind == "ffn_moe_weights" ? 1 : 0;
        if (weight_stage && tensor->type == GGML_TYPE_F32 &&
                tensor->ne[0] == 1 && tensor->ne[1] > 0 && tensor->ne[1] <= max_experts &&
                tensor->nb[1] == sizeof(float) && (tensor->ne[2] == 1 || tensor->ne[2] == token_count) && tensor->ne[3] == 1) {
            if (!ask) {
                auto & layer = layers[index];
                if (weight_stage >= layer.weight_stage) {
                    layer.weight_stage = weight_stage;
                    layer.weights = read<float>(tensor, tensor->ne[1], (tensor->ne[2] - 1) * tensor->nb[2]);
                }
            }
            return true;
        }
        return !ask;
    }
};

// The vision or audio encoder that turns media into tokens. It runs before the
// language model, on a graph of its own.
class Encoder {
public:
    void begin() {
        layers.clear();
        armed = true;
    }

    // Null when no media was encoded since `begin`, for example because it was still cached.
    nlohmann::ordered_json finish() {
        if (layers.empty()) {
            return nullptr;
        }
        auto result = nlohmann::ordered_json::array();
        for (const auto & [index, strengths] : layers) {
            result.push_back({{"layer", index + 1}, {"strengths", rounded(strengths)}});
        }
        layers.clear();
        return {{"tensor", tensor_kind}, {"width", width}, {"patches", patches}, {"layers", std::move(result)}};
    }

    static bool callback(ggml_tensor * tensor, bool ask, void * data) {
        return static_cast<Encoder *>(data)->observe(tensor, ask);
    }

private:
    static constexpr int64_t shown = 16;

    bool armed = false;
    std::string tensor_kind;
    int64_t width = 0;
    int64_t patches = 0;
    std::map<int, std::vector<float>> layers;

    bool observe(ggml_tensor * tensor, bool ask) {
        const auto [kind, index] = parse(tensor);
        if (!armed || index < 0 || index >= 256 || kind != "layer_out" || tensor->type != GGML_TYPE_F32 ||
                tensor->nb[0] != sizeof(float) || tensor->ne[0] < 2 || tensor->ne[1] < 1 || tensor->ne[3] != 1) {
            return !ask;
        }
        if (ask) {
            return true;
        }
        // Several pictures may pass in turn. The last one stays.
        tensor_kind = kind;
        width = tensor->ne[0];
        patches = tensor->ne[1];
        auto & strengths = layers[index];
        strengths.clear();
        // How strong the signal is in patches spread over the picture, in the encoder's order.
        const auto count = std::min(shown, patches);
        for (int64_t i = 0; i < count; ++i) {
            const auto values = read<float>(tensor, width, (i * patches / count) * tensor->nb[1]);
            double sum = 0;
            for (const float value : values) {
                sum += double(value) * value;
            }
            strengths.push_back(float(std::sqrt(sum / double(width))));
        }
        return true;
    }
};

} // namespace rune_trace
