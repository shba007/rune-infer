#!/usr/bin/env node
/**
 * Model Security Scanner for GGUF & Local AI Model Stores
 * Checks for:
 *  1. Poisoned GGUF Jinja chat templates / metadata (shell/PowerShell/URL/trigger injections)
 *  2. Hidden trailing dead-space payloads after the final GGUF tensor (PE/MZ executables, scripts)
 *  3. High-risk pickle/executable extensions (.pt, .pth, .pkl, .ckpt, .h5, .exe, .ps1, etc.)
 *
 * Usage:
 *   node scan_model_security.js [path-to-model-file-or-dir]
 */

const fs = require('fs');
const path = require('path');

const DEFAULT_ROOT = 'D:/Projects/Public/rune/code-models';
const target = process.argv[2] ? path.resolve(process.argv[2]) : (fs.existsSync(DEFAULT_ROOT) ? DEFAULT_ROOT : process.cwd());

const GGML_TYPE_INFO = {
  0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20], 6: [32, 22], 7: [32, 24],
  8: [32, 34], 9: [32, 36], 10: [256, 84], 11: [256, 110], 12: [256, 144],
  13: [256, 176], 14: [256, 210], 15: [256, 292], 16: [256, 66], 17: [256, 74],
  18: [256, 110], 19: [256, 50], 20: [32, 18], 21: [256, 110], 22: [256, 82],
  23: [256, 136], 24: [1, 1], 25: [1, 2], 26: [1, 4], 27: [1, 8], 28: [1, 8],
  29: [256, 56], 30: [1, 2], 34: [256, 54], 35: [256, 66]
};

const SUSPICIOUS_RE = /(powershell|pwsh|cmd\.exe|invoke-webrequest|invoke-expression|\biex\b|\birm\b|http:\/\/|https:\/\/|wordpress|wp-content|curl\s|wget\s|frombase64string|mshta|rundll32|regsvr32|certutil|what is)/i;
const RISKY_EXTS = new Set(['.pt', '.pth', '.pkl', '.pickle', '.ckpt', '.h5', '.exe', '.dll', '.bat', '.ps1', '.sh']);

class BufReader {
  constructor(fd, fileSize) {
    this.fd = fd;
    this.fileSize = fileSize;
    this.pos = 0;
  }
  readBytes(n) {
    const buf = Buffer.allocUnsafe(n);
    const read = fs.readSync(this.fd, buf, 0, n, this.pos);
    this.pos += read;
    if (read !== n) throw new Error('Unexpected EOF');
    return buf;
  }
  u32() { return this.readBytes(4).readUInt32LE(0); }
  u64() { return Number(this.readBytes(8).readBigUInt64LE(0)); }
  str() {
    const len = this.u64();
    if (len > 100 * 1024 * 1024) throw new Error('String too large: ' + len);
    return this.readBytes(len).toString('utf8');
  }
  skipStr() {
    const len = this.u64();
    this.pos += len;
  }
  skipVal(type) {
    switch (type) {
      case 0: case 1: case 7: this.pos += 1; break;
      case 2: case 3: this.pos += 2; break;
      case 4: case 5: case 6: this.pos += 4; break;
      case 8: this.skipStr(); break;
      case 9: {
        const elemType = this.u32();
        const count = this.u64();
        for (let i = 0; i < count; i++) this.skipVal(elemType);
        break;
      }
      case 10: case 11: case 12: this.pos += 8; break;
      default: throw new Error('Unknown GGUF value type: ' + type);
    }
  }
}

function inspectGguf(filePath) {
  const st = fs.statSync(filePath);
  const fd = fs.openSync(filePath, 'r');
  try {
    const r = new BufReader(fd, st.size);
    const magic = r.readBytes(4).toString('ascii');
    if (magic !== 'GGUF') return { file: filePath, error: 'Not GGUF magic: ' + magic };
    r.u32(); // version
    const tensorCount = r.u64();
    const kvCount = r.u64();

    let alignment = 32;
    let chatTemplate = null;
    const suspiciousKv = [];

    for (let i = 0; i < kvCount; i++) {
      const key = r.str();
      const vtype = r.u32();
      if (key === 'general.alignment' && vtype === 4) {
        alignment = r.u32();
      } else if (key === 'tokenizer.chat_template' && vtype === 8) {
        chatTemplate = r.str();
        if (SUSPICIOUS_RE.test(chatTemplate)) {
          suspiciousKv.push({ key, match: chatTemplate.match(SUSPICIOUS_RE)[0] });
        }
      } else if (vtype === 8) {
        const val = r.str();
        if (SUSPICIOUS_RE.test(val) && !/license|source|url|description/i.test(key)) {
          suspiciousKv.push({ key, match: val.match(SUSPICIOUS_RE)[0] });
        }
      } else {
        r.skipVal(vtype);
      }
    }

    let maxEnd = 0;
    const unknownTypes = new Set();
    for (let i = 0; i < tensorCount; i++) {
      r.skipStr();
      const nDims = r.u32();
      let nElem = 1;
      for (let d = 0; d < nDims; d++) nElem *= r.u64();
      const ttype = r.u32();
      const offset = r.u64();
      const info = GGML_TYPE_INFO[ttype];
      if (info) {
        const [bs, tb] = info;
        const nBytes = Math.ceil(nElem / bs) * tb;
        if (offset + nBytes > maxEnd) maxEnd = offset + nBytes;
      } else {
        unknownTypes.add(ttype);
      }
    }

    const dataStart = Math.ceil(r.pos / alignment) * alignment;
    const trailingBytes = st.size - (dataStart + maxEnd);

    let peInTail = false;
    let suspiciousInTail = false;
    if (trailingBytes > 0) {
      const scanLen = Math.min(trailingBytes, 20 * 1024 * 1024);
      const tailBuf = Buffer.allocUnsafe(scanLen);
      fs.readSync(fd, tailBuf, 0, scanLen, dataStart + maxEnd);
      if (tailBuf.includes('This program cannot be run in DOS mode') || (tailBuf.length >= 2 && tailBuf[0] === 0x4d && tailBuf[1] === 0x5a)) {
        peInTail = true;
      }
      if (SUSPICIOUS_RE.test(tailBuf.toString('latin1'))) {
        suspiciousInTail = true;
      }
    }

    return {
      file: filePath.replace(/\\/g, '/'),
      sizeMB: +(st.size / (1024 * 1024)).toFixed(2),
      trailingBytes,
      unknownTypes: Array.from(unknownTypes),
      chatTemplateLen: chatTemplate ? chatTemplate.length : 0,
      suspiciousKv,
      peInTail,
      suspiciousInTail
    };
  } finally {
    fs.closeSync(fd);
  }
}

function collectFiles(p) {
  const st = fs.statSync(p);
  if (!st.isDirectory()) return [p];
  let out = [];
  for (const item of fs.readdirSync(p)) {
    out = out.concat(collectFiles(path.join(p, item)));
  }
  return out;
}

const allFiles = collectFiles(target);
const ggufFiles = allFiles.filter(f => f.toLowerCase().endsWith('.gguf'));
const riskyFiles = allFiles.filter(f => RISKY_EXTS.has(path.extname(f).toLowerCase()));

let alertCount = 0;
console.log(`Scanning ${ggufFiles.length} GGUF file(s) under ${target}...`);
ggufFiles.forEach(f => {
  try {
    const res = inspectGguf(f);
    const flags = [];
    if (res.suspiciousKv.length) flags.push('SUSPICIOUS_KV=' + JSON.stringify(res.suspiciousKv));
    if (res.peInTail) flags.push('PE_EXECUTABLE_IN_TAIL');
    if (res.suspiciousInTail) flags.push('SUSPICIOUS_STRING_IN_TAIL');
    if (res.trailingBytes > 1024) flags.push('TRAILING_BYTES=' + res.trailingBytes);
    if (res.unknownTypes.length) flags.push('UNKNOWN_TENSOR_TYPES=' + res.unknownTypes.join(','));
    if (flags.length) alertCount++;
    console.log(`${flags.length ? '[ALERT]' : '[CLEAN]'} ${path.basename(res.file)} (${res.sizeMB} MB) | trailing=${res.trailingBytes}B | chat_tpl=${res.chatTemplateLen || 'none'}${flags.length ? ' | ' + flags.join('; ') : ''}`);
  } catch (e) {
    alertCount++;
    console.log(`[ERROR] ${f}: ${e.message}`);
  }
});

if (riskyFiles.length) {
  console.log(`\n[WARN] Found ${riskyFiles.length} risky/pickle/executable file(s):`);
  riskyFiles.forEach(f => console.log(`  - ${f.replace(/\\/g, '/')}`));
}

process.exit(alertCount > 0 ? 1 : 0);
