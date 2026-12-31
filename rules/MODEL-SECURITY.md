# Model Download & Security Guidelines

Follow this checklist **before** and **after** downloading any new local AI model into `code-models` or registering it in `code-infer/config/catalog.json` and `code-infer/public/registry/models.v2.json`.

---

## 1. Before Downloading a Model

1. **Prefer Safe Data-Only Formats**:
   * **Safe**: `.gguf`, `.safetensors`, `.onnx`, `.tflite`, `.basalt`.
   * **Avoid**: PyTorch pickle weights (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.bin` pickle) and untrusted Keras `.h5` files unless you convert them or verify provenance.
2. **Verify Uploader Provenance**:
   * Prefer official organizations (`Qwen`, `unsloth`, `ggml-org`, `bartowski`, `google`, `facebook`, `nvidia`, `openai`) over anonymous/throwaway accounts, especially for `"uncensored"` / `"obliterated"` / `"abliterated"` community GGUFs.
3. **Pin Cryptographic Hashes**:
   * Record the expected `sha256` and `size_bytes` in `code-infer/public/registry/models.v2.json` (or `extra.sha256` / `extra.size_bytes` in `catalog.json`).

---

## 2. After Downloading a Model

1. **Run the Automated Security Scanner**:
   ```powershell
   node D:\Projects\Public\rune\code-models\scan_model_security.js <path-to-new-model-or-folder>
   ```
   The scanner checks:
   * **Poisoned GGUF Jinja `tokenizer.chat_template`** (detects injected `powershell`, `cmd.exe`, `irm`/`iex`, `curl`/`wget`, URLs, or prompt-trigger injections).
   * **Trailing Dead-Space Payloads** (verifies exact GGUF tensor end-offset vs. file size and scans trailing bytes for embedded Windows `MZ`/PE executables or scripts).
   * **High-Risk Extensions** (flags `.pt`, `.pth`, `.pkl`, `.ckpt`, `.h5`, `.exe`, `.ps1`, `.bat`).
2. **Runtime Hardening (`llama-server`)**:
   * Never copy-paste model-generated terminal/PowerShell commands blindly.
   * For unverified community GGUFs, override the embedded metadata template with `--chat-template` or `--chat-template-file` in `catalog.json` (`local.args`).
3. **Verify Integrity**:
   ```powershell
   Get-FileHash -Path <model-file> -Algorithm SHA256
   ```
   Confirm the SHA-256 matches the pinned hash in `models.v2.json` or `catalog.json`.
