#!/usr/bin/env bash

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common/driver_helpers.sh
. "$here/../common/driver_helpers.sh"

base_url="http://127.0.0.1:18081"
wait_rune_server "$base_url/health" 20
wait_rune_model "$base_url" "embeddinggemma-2-text-740m-ud-q6-k-xl" 30
wait_rune_model "$base_url" "kokoro-82m-q8-0" 30
wait_rune_model "$base_url" "whisper-large-v3" 30
wait_rune_model "$base_url" "qwen3.5-4b-q4-k-m" 30
wait_rune_model "$base_url" "qwen4-35b-a3b-nvfp4" 30

# 1. Text Embeddings (llama-cpp)
demo_post "$base_url/v1/embeddings" '{
  "model": "embeddinggemma-2-text-740m-ud-q6-k-xl",
  "input": "Rune Infer: one endpoint for every modality, local or cloud."
}' >/dev/null

sleep 0.5

# 2. Text-to-Speech (audio-cpp)
tts_wav="target/demo_tts_tmp.wav"
demo_post "$base_url/v1/audio/speech" '{
  "model": "kokoro-82m-q8-0",
  "input": "Rune Infer unified multi-engine gateway is operational.",
  "response_format": "wav"
}' 45 >"$tts_wav"

sleep 0.5

# 3. Speech-to-Text (crispasr)
curl --silent --fail --max-time 45 \
  --header "Authorization: Bearer rune-demo-secure-key" \
  -F "model=whisper-large-v3" \
  -F "file=@$tts_wav" \
  "$base_url/v1/audio/transcriptions" >/dev/null || true

rm -f "$tts_wav"
sleep 0.5

# 4. Chat Completion (llama-cpp)
demo_post "$base_url/v1/chat/completions" '{
  "model": "qwen3.5-4b-q4-k-m",
  "messages": [
    { "role": "user", "content": "Summarize the architectural philosophy of unified AI gateways in two sentences." }
  ],
  "max_tokens": 64
}' >/dev/null

sleep 0.5

# 5. Flagship Chat Completion (basalt · Qwen4 35B A3B NVFP4) — stays warm in VRAM for CLI tab
demo_post "$base_url/v1/chat/completions" '{
  "model": "qwen4-35b-a3b-nvfp4",
  "messages": [
    { "role": "user", "content": "State one advantage of running quantized 35B MoE models locally." }
  ],
  "max_tokens": 48
}' 120 >/dev/null
