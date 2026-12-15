#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace rune_trace {

struct Layer {
    std::vector<float> activation;
    int64_t activation_width = 0;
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

    void begin(int tokens = 1) {
        token_count = tokens;
        layers.clear();
        armed = true;
    }

    nlohmann::ordered_json finish(int token_id, int token_position, int context_size) {
        armed = false;
        auto result = nlohmann::ordered_json::array();
        for (const auto & [index, value] : layers) {
            nlohmann::ordered_json layer = {{"layer", index + 1}};
            if (!value.activation.empty()) {
                layer["activation"] = {
                    {"tensor", "ffn_out"}, {"width", value.activation_width},
                    {"values", value.activation},
                };
            }
            if (!value.experts.empty()) {
                layer["expert_ids"] = value.experts;
                if (value.weights.size() == value.experts.size()) {
                    layer["expert_weights"] = value.weights;
                }
            }
            if (!value.router_matrix.empty()) {
                layer["matrix"] = {
                    {"tensor", "ffn_gate_inp.weight"}, {"shape", value.router_shape},
                    {"rows", matrix_rows}, {"columns", matrix_columns},
                    {"values", value.router_matrix},
                };
            }
            result.push_back(std::move(layer));
        }
        return {
            {"version", 1}, {"engine", "llama.cpp"}, {"layer_count", layer_count},
            {"token_id", token_id}, {"token_position", token_position},
            {"context_size", context_size}, {"layers", std::move(result)},
        };
    }

    static bool callback(ggml_tensor * tensor, bool ask, void * data) {
        return static_cast<Capture *>(data)->observe(tensor, ask);
    }

private:
    int token_count = 0;
    static constexpr int max_experts = 32;
    static constexpr int matrix_rows = 4;
    static constexpr int matrix_columns = 8;

    bool armed = false;
    int layer_count;
    int sample_width;
    std::map<int, Layer> layers;

    template<typename T>
    static std::vector<T> read(const ggml_tensor * tensor, int64_t count, size_t offset) {
        std::vector<T> values(count);
        ggml_backend_tensor_get(tensor, values.data(), offset, values.size() * sizeof(T));
        return values;
    }

    bool observe(ggml_tensor * tensor, bool ask) {
        if (!armed) {
            return !ask;
        }
        const std::string_view name(ggml_get_name(tensor));
        const auto dash = name.rfind('-');
        if (dash == std::string_view::npos) {
            return !ask;
        }
        int index = -1;
        const auto parsed = std::from_chars(name.data() + dash + 1, name.data() + name.size(), index);
        if (parsed.ec != std::errc() || parsed.ptr != name.data() + name.size() || index < 0 || index >= layer_count) {
            return !ask;
        }
        const auto kind = name.substr(0, dash);
        if (kind == "ffn_out" && tensor->type == GGML_TYPE_F32 &&
                tensor->nb[0] == sizeof(float) && tensor->ne[0] > 0 &&
                (tensor->ne[1] == 1 || tensor->ne[1] == token_count) && tensor->ne[2] == 1 && tensor->ne[3] == 1) {
            if (!ask) {
                auto & layer = layers[index];
                layer.activation_width = tensor->ne[0];
                layer.activation = read<float>(tensor, std::min<int64_t>(sample_width, tensor->ne[0]), (tensor->ne[1] - 1) * tensor->nb[1]);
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

} // namespace rune_trace
