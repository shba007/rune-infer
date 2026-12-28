#!/usr/bin/env node
// Bun or Node.js with a built-in WebSocket client.
import { spawn } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';

const preferredModel = process.env.RUNE_LIVE_MODEL;
const sampleRate = 24_000;
const frameSamples = 3_200;
const frameBytes = frameSamples * Int16Array.BYTES_PER_ELEMENT;
const maxBufferedFrames = 3;
const token = randomBytes(24).toString('hex');

let config = {};
try {
  config = JSON.parse(readFileSync(new URL('../config/server.json', import.meta.url)));
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
}
const configured = config.server ?? {};
const key = configured.api_key || process.env.RUNE_API_KEY || process.env.API_KEY;
const listen = config.bundled_defaults?.listen?.worker ?? {};
const host = process.env.RUNE_WORKER_HOST || configured.host || listen.host;
const workerPort = process.env.RUNE_WORKER_PORT || configured.port || listen.port;
const baseUrl = new URL(process.env.RUNE_INFER_URL || `http://${host}:${workerPort}`);
if (!['127.0.0.1', 'localhost', '[::1]'].includes(baseUrl.hostname) || !['http:', 'https:'].includes(baseUrl.protocol) || baseUrl.username || baseUrl.password) {
  throw new Error('RUNE_INFER_URL must be a loopback HTTP(S) URL.');
}
const modelsUrl = new URL('/v1/models', baseUrl);
const upstream = new URL('/v1/live/sessions', baseUrl);
upstream.protocol = baseUrl.protocol === 'https:' ? 'wss:' : 'ws:';
if (typeof WebSocket === 'undefined') throw new Error('Run with Node.js 22.4 or later.');

const page = '<!doctype html>' + String.raw`
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice call · Rune Infer</title>
<style>
*{box-sizing:border-box}
body{margin:0;min-height:100svh;display:grid;place-items:center;padding:16px;color:#edf4f0;background:#101412;font:16px system-ui,sans-serif}
main{width:min(100%,440px);min-height:min(690px,calc(100svh - 32px));display:flex;flex-direction:column;align-items:center;justify-content:space-between;gap:30px;padding:clamp(23px,6vw,40px);background:radial-gradient(ellipse at 50% 25%,#263c33,#1a2520 58%,#191f1c);border:1px solid #35463d;border-radius:38px}
.identity{text-align:center;padding-top:12px}
.avatar{margin:0 auto 25px;width:112px;height:112px;display:grid;place-items:center;border-radius:50%;background:#a1e6c6;color:#163a2a;font-size:53px;font-weight:600;box-shadow:0 0 0 12px #a1e6c61c}
main[data-state="connected"] .avatar{animation:pulse 3s ease-in-out infinite}
@keyframes pulse{50%{box-shadow:0 0 0 17px #a1e6c61c}}
@media(prefers-reduced-motion:reduce){main[data-state] .avatar{animation:none}}
h1{margin:0;font-size:2.5rem;font-weight:600;letter-spacing:-.05em}
#status{margin:8px 0 0;color:#bbcec2;min-height:1.5em;font-variant-numeric:tabular-nums}
#caption{color:#e0ece5;text-align:center;line-height:1.5;overflow-wrap:anywhere}
#caption:empty{display:none}
.mic-meter{width:100%}
.mic-meter canvas{display:block;width:100%;height:56px;background:#141e19;border:1px solid #43574d;border-radius:14px}
.mic-readout{display:flex;justify-content:space-between;flex-wrap:wrap;gap:4px 12px;margin-bottom:7px;color:#bbcec2;font-size:.8125rem;font-variant-numeric:tabular-nums}
#mic-send{margin:7px 0 0;color:#bbcec2;font-size:.8125rem}
.settings{width:100%;text-align:left;font-size:.875rem;color:#dce9e1}
.settings details{margin-top:12px}
.settings summary{cursor:pointer}
input,select{display:block;width:100%;margin-top:8px;padding:10px 12px;border-radius:12px;border:1px solid #627b6d;background:#141e19;color:inherit}
#refresh{margin-top:10px;text-decoration:underline;min-width:0}
.controls{display:flex;justify-content:center;gap:28px;width:100%;min-height:100px}
button{font:inherit;color:inherit;background:transparent;border:0;padding:0;cursor:pointer;min-width:76px}
button:disabled{opacity:.35;cursor:default}
button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #fff;outline-offset:5px}
.icon{display:grid;place-items:center;margin:0 auto 8px;width:64px;height:64px;border-radius:50%;background:#354940;font-size:26px}
.microphone{display:block;width:19px;height:20px;border:2px solid currentColor;border-top:0;border-radius:0 0 12px 12px;position:relative;margin-top:3px}
.microphone::before,.microphone::after{content:"";position:absolute;left:50%;transform:translateX(-50%);background:currentColor}
.microphone::before{width:8px;height:16px;top:-4px;border-radius:6px}
.microphone::after{width:2px;height:5px;bottom:-6px}
#call .icon{background:#a1e6c6;color:#163a2a}
#call[data-end="true"] .icon{background:#ffb4ac;color:#591b17}
button[aria-pressed="true"] .icon{background:#ecf5ee;color:#14281c}
@media(max-height:720px){
main{gap:18px;padding:22px}
.identity{padding-top:0}
.avatar{width:84px;height:84px;margin-bottom:16px;font-size:40px}
h1{font-size:2rem}
#caption{margin:0}
.controls{min-height:82px}
.mic-meter canvas{height:44px}
}
</style></head>
<body><main>
<div class="identity"><div class="avatar" aria-hidden="true">&#9742;</div><h1>Voice call</h1><p id="status" role="status">Loading voice models…</p></div>
<section id="mic-meter" class="mic-meter" aria-label="Microphone input" hidden>
<div class="mic-readout"><span>Your microphone</span><span id="mic-level">Waiting for input</span></div>
<canvas id="mic-wave" aria-hidden="true"></canvas>
<p id="mic-send">Waiting for connection</p>
</section>
<p id="caption" aria-live="off"></p>
<div class="settings">
<label for="model">Speech-to-speech model</label><select id="model" disabled></select>
<details id="setup"><summary>API key (optional)</summary><input id="key" aria-label="Rune Infer API key" type="password" autocomplete="off" spellcheck="false"></details>
<button id="refresh" type="button">Refresh models</button>
</div>
<div class="controls">
<button id="mute" type="button" aria-pressed="false" disabled><span class="icon" aria-hidden="true"><span class="microphone"></span></span><span id="mute-label">Mute</span></button>
<button id="call" type="button" disabled><span class="icon" aria-hidden="true">&#9742;</span><span id="call-label">Call</span></button>
</div></main><script src="/app.js" defer></script></body></html>
`;

const capture = String.raw`
class CallCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.frameSamples = options.processorOptions.frameSamples;
    this.frame = new Int16Array(this.frameSamples);
    this.offset = 0;
  }
  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    for (const sample of samples) {
      const clamped = Math.max(-1, Math.min(1, sample));
      this.frame[this.offset++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
      if (this.offset === this.frame.length) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Int16Array(this.frameSamples);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('call-capture', CallCapture);
`;

const app = 'const settings = ' + JSON.stringify({ preferredModel, sampleRate, frameSamples }) + ';\n' + String.raw`
const token = location.hash.slice(1) || sessionStorage.getItem('rune-voice-call-token');
if (location.hash) {
  sessionStorage.setItem('rune-voice-call-token', token);
  history.replaceState(null, '', '/');
}
const screen = document.querySelector('main');
const call = document.querySelector('#call');
const mute = document.querySelector('#mute');
const status = document.querySelector('#status');
const caption = document.querySelector('#caption');
const micMeter = document.querySelector('#mic-meter');
const micWave = document.querySelector('#mic-wave');
const micLevel = document.querySelector('#mic-level');
const micSend = document.querySelector('#mic-send');
const keyInput = document.querySelector('#key');
const modelPicker = document.querySelector('#model');
const refresh = document.querySelector('#refresh');
const requestHeaders = { 'X-Call-Token': token, 'Content-Type': 'application/json' };
let active;
let loadingModels = false;

async function loadModels() {
  if (active || loadingModels) return;
  const selected = modelPicker.value;
  loadingModels = true;
  render('idle', 'Loading voice models…');
  try {
    const response = await fetch('/models', {
      method: 'POST', headers: requestHeaders, body: JSON.stringify({ apiKey: keyInput.value.trim() })
    });
    if (!response.ok) {
      if (response.status === 401) document.querySelector('#setup').open = true;
      throw new Error(await response.text());
    }
    const models = await response.json();
    modelPicker.replaceChildren(...models.map(id => new Option(id, id)));
    const preferred = [selected, settings.preferredModel].find(id => models.includes(id));
    if (preferred) modelPicker.value = preferred;
    status.textContent = models.length ? 'Ready to call' : 'No live speech-to-speech models configured';
  } catch (error) {
    modelPicker.replaceChildren();
    status.textContent = error.message || 'Unable to list voice models';
  } finally {
    loadingModels = false;
    updateControls();
  }
}

function updateControls() {
  modelPicker.disabled = Boolean(active) || loadingModels || !modelPicker.options.length;
  keyInput.disabled = Boolean(active) || loadingModels;
  refresh.disabled = !token || Boolean(active) || loadingModels;
  call.disabled = !token || (!active && (loadingModels || !modelPicker.value));
}

refresh.onclick = loadModels;
keyInput.addEventListener('change', loadModels);
if (token) {
  fetch('/opened', { method: 'POST', headers: { 'X-Call-Token': token } }).catch(() => {});
  void loadModels();
} else {
  updateControls();
  status.textContent = 'Open the full URL from the terminal';
}

function render(state, message) {
  screen.dataset.state = state;
  call.dataset.end = String(state !== 'idle');
  document.querySelector('#call-label').textContent = state === 'idle' ? 'Call' : 'End call';
  mute.disabled = state !== 'connected';
  status.textContent = message;
  updateControls();
}

function stop(session, message) {
  if (active !== session) return;
  active = undefined;
  session.controller.abort();
  session.stream?.getTracks().forEach(track => track.stop());
  session.context?.close().catch(() => {});
  clearInterval(session.timer);
  micMeter.hidden = true;
  mute.setAttribute('aria-pressed', 'false');
  document.querySelector('#mute-label').textContent = 'Mute';
  render('idle', message);
}

function drawMicrophone(bytes) {
  const samples = bytes && new Int16Array(bytes);
  const scale = window.devicePixelRatio || 1;
  const width = Math.round(micWave.clientWidth * scale);
  const height = Math.round(micWave.clientHeight * scale);
  if (micWave.width !== width) micWave.width = width;
  if (micWave.height !== height) micWave.height = height;
  const drawing = micWave.getContext('2d');
  drawing.clearRect(0, 0, width, height);
  drawing.strokeStyle = '#43574d';
  drawing.beginPath();
  drawing.moveTo(0, height / 2);
  drawing.lineTo(width, height / 2);
  drawing.stroke();
  if (!samples?.length || !width) return -Infinity;

  let sumSquares = 0;
  let peak = 0;
  for (const sample of samples) {
    sumSquares += sample * sample;
    peak = Math.max(peak, Math.abs(sample));
  }
  const amplitude = height * 0.45 / Math.max(4_096, peak);
  drawing.strokeStyle = '#a1e6c6';
  drawing.beginPath();
  for (let x = 0; x < width; x++) {
    const start = Math.floor(x * samples.length / width);
    const end = Math.max(start + 1, Math.floor((x + 1) * samples.length / width));
    let low = 0;
    let high = 0;
    for (let i = start; i < end; i++) {
      low = Math.min(low, samples[i]);
      high = Math.max(high, samples[i]);
    }
    drawing.moveTo(x, height / 2 - high * amplitude);
    drawing.lineTo(x, height / 2 - low * amplitude);
  }
  drawing.stroke();
  return 20 * Math.log10(Math.sqrt(sumSquares / samples.length) / 32_768);
}

function play(session, encoded) {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  const pcm = new DataView(bytes.buffer);
  const context = session.context;
  const buffer = context.createBuffer(1, bytes.length / 2, settings.sampleRate);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < channel.length; i++) channel[i] = pcm.getInt16(i * 2, true) / 32768;
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  const now = context.currentTime;
  const start = Math.max(now + 0.025, session.playAt || 0);
  if (start - now > 0.7) return;
  source.start(start);
  session.playAt = start + buffer.duration;
}

function sendAudio(session, bytes) {
  if (active !== session || session.ending) return;
  const muted = session.muted;
  const level = drawMicrophone(muted ? null : bytes);
  micLevel.textContent = muted ? 'Muted' : (Number.isFinite(level) ? Math.round(level) + ' dBFS' : 'Quiet');
  if (!session.ready || session.pending) return;
  session.pending = true;
  fetch('/audio', {
    method: 'POST', headers: { 'X-Call-Token': token, 'Content-Type': 'application/octet-stream' },
    body: muted ? new ArrayBuffer(bytes.byteLength) : bytes,
    signal: session.controller.signal
  }).then(response => {
    if (active !== session || session.ending || muted !== session.muted) return;
    if (response.ok) {
      if (!muted && level >= -50) session.voicedSeconds += bytes.byteLength / 2 / settings.sampleRate;
      micSend.textContent = muted ? 'Sending silence' : 'To Rune Infer · ' + session.voicedSeconds.toFixed(1) + ' s of audible input sent';
    } else if (response.status === 429) {
      micSend.textContent = 'Audio queue busy';
    } else {
      stop(session, 'Audio connection lost');
    }
  }).catch(() => {
    if (!session.ending) stop(session, 'Audio connection lost');
  }).finally(() => { session.pending = false; });
}

function connected(session) {
  session.ready = true;
  const started = Date.now();
  render('connected', '00:00');
  micSend.textContent = 'Connected · waiting for microphone audio';
  session.timer = setInterval(() => {
    const elapsed = Math.floor((Date.now() - started) / 1000);
    const minutes = String(Math.floor(elapsed / 60)).padStart(2, '0');
    const seconds = String(elapsed % 60).padStart(2, '0');
    status.textContent = minutes + ':' + seconds;
  }, 1000);
}

async function start() {
  if (!modelPicker.value || loadingModels) return;
  const request = { model: modelPicker.value, apiKey: keyInput.value.trim() };
  const session = { controller: new AbortController(), muted: false, pending: false, voicedSeconds: 0 };
  active = session;
  caption.textContent = '';
  micMeter.hidden = false;
  drawMicrophone(null);
  micLevel.textContent = 'Waiting for input';
  micSend.textContent = 'Waiting for connection';
  render('connecting', 'Connecting…');
  try {
    session.context = new AudioContext({ sampleRate: settings.sampleRate });
    if (session.context.sampleRate !== settings.sampleRate) throw new Error('This browser could not open 24 kHz audio');
    await session.context.resume();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
    });
    if (active !== session) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    session.stream = stream;
    await session.context.audioWorklet.addModule('/capture.js');
    const microphone = session.context.createMediaStreamSource(stream);
    const processor = new AudioWorkletNode(session.context, 'call-capture', {
      numberOfInputs: 1, numberOfOutputs: 0,
      processorOptions: { frameSamples: settings.frameSamples }
    });
    processor.port.onmessage = event => sendAudio(session, event.data);
    microphone.connect(processor);
    const response = await fetch('/call', {
      method: 'POST', headers: requestHeaders,
      body: JSON.stringify(request), signal: session.controller.signal
    });
    if (!response.ok) throw new Error(await response.text());
    let pending = '';
    for await (const text of response.body.pipeThrough(new TextDecoderStream())) {
      pending += text;
      let newline;
      while ((newline = pending.indexOf('\n')) !== -1) {
        const event = JSON.parse(pending.slice(0, newline));
        pending = pending.slice(newline + 1);
        if (event.type === 'session.started') connected(session);
        if (event.type === 'session.output_audio.delta') play(session, event.delta);
        if (event.type === 'session.output_transcript.delta') caption.textContent = (caption.textContent + event.delta).slice(-240);
        if (event.type === 'error') throw new Error(event.error.message);
        if (event.type === 'session.closed') {
          stop(session, event.reason === 'expired' ? 'Call time limit reached' : 'Call ended');
          return;
        }
      }
    }
    stop(session, 'Call ended');
  } catch (error) {
    stop(session, error.name === 'NotAllowedError' ? 'Microphone access denied' : (error.message || 'Unable to connect'));
  }
}

call.onclick = () => {
  if (!active) return void start();
  const session = active;
  if (!session.ready || session.ending) return stop(session, 'Call ended');
  session.ending = true;
  clearInterval(session.timer);
  status.textContent = 'Ending…';
  fetch('/hangup', { method: 'POST', headers: { 'X-Call-Token': token }, signal: session.controller.signal })
    .then(response => { if (!response.ok) stop(session, 'Call ended'); })
    .catch(() => stop(session, 'Call ended'));
};
mute.onclick = () => {
  if (!active?.ready) return;
  active.muted = !active.muted;
  if (active.muted) {
    drawMicrophone(null);
    micLevel.textContent = 'Muted';
    micSend.textContent = 'Sending silence';
  }
  mute.setAttribute('aria-pressed', String(active.muted));
  document.querySelector('#mute-label').textContent = active.muted ? 'Unmute' : 'Mute';
};
`;

async function readBody(request, limit) {
  const parts = [];
  let size = 0;
  for await (const part of request) {
    size += part.length;
    if (size > limit) throw new Error('Request is too large');
    parts.push(part);
  }
  return Buffer.concat(parts);
}

let activeCall;
function authorization(apiKey) {
  return apiKey ? { Authorization: 'Bearer ' + apiKey } : {};
}

function supportsLiveSpeech(model) {
  if (typeof model.live_speech_to_speech === 'boolean') return model.live_speech_to_speech;
  // Older Rune Infer builds advertised speech.cpp dialogue through the model catalog.
  return model.engine === 'speech-cpp'
    && model.tasks?.includes('audio-to-audio')
    && model.capabilities?.includes('Spoken Dialogue');
}

function openCall(response, model, apiKey) {
  const socket = new WebSocket(upstream, { headers: authorization(apiKey) });
  const session = { socket, ready: false };
  activeCall = session;
  response.writeHead(200, { 'Content-Type': 'application/x-ndjson', 'Cache-Control': 'no-store' });
  response.flushHeaders();
  const stop = () => {
    if (activeCall === session) activeCall = undefined;
    if (socket.readyState < WebSocket.CLOSING) socket.close();
    response.end();
  };
  const emit = event => {
    if (response.destroyed || response.writableEnded) return;
    if (response.writableLength > frameBytes * 24) return stop();
    response.write(JSON.stringify(event) + '\n');
  };
  response.on('close', stop);
  socket.onopen = () => socket.send(JSON.stringify({
    type: 'session.start',
    session: { model, audio: { format: { type: 'audio/pcm', rate: sampleRate } } }
  }));
  socket.onmessage = message => {
    const event = JSON.parse(message.data);
    if (event.type === 'session.started') session.ready = true;
    if (event.type === 'error' && event.error?.code === 'audio_backpressure') return;
    emit(event);
    if (event.type === 'error' || event.type === 'session.closed') stop();
  };
  socket.onerror = () => {
    emit({ type: 'error', error: { message: 'Check that Rune Infer is running, its Live endpoint is available, and the API key is correct.' } });
    stop();
  };
  socket.onclose = stop;
}

const assets = new Map([
  ['/', ['text/html; charset=utf-8', page]],
  ['/app.js', ['text/javascript; charset=utf-8', app]],
  ['/capture.js', ['text/javascript; charset=utf-8', capture]]
]);
let pageOpened = false;
const server = createServer(async (request, response) => {
  const send = (status, message = '') => { response.writeHead(status); response.end(message); };
  const { port } = server.address();
  if (request.headers.host !== '127.0.0.1:' + port) return send(403);
  if (request.method === 'GET' && assets.has(request.url)) {
    const [type, body] = assets.get(request.url);
    response.writeHead(200, {
      'Content-Type': type,
      'Cache-Control': 'no-store',
      'Content-Security-Policy': "default-src 'self'; style-src 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'"
    });
    return response.end(body);
  }
  if (request.method !== 'POST' || request.headers['x-call-token'] !== token) return send(403);
  if (request.url === '/opened') {
    if (!pageOpened) console.log('Call screen opened. Select a model and click Call.');
    pageOpened = true;
    return send(204);
  }
  try {
    if (request.url === '/models' || request.url === '/call') {
      const body = JSON.parse((await readBody(request, 4096)).toString('utf8'));
      if (typeof body.apiKey !== 'string') return send(400, 'Invalid API key field');
      const apiKey = body.apiKey.trim() || key;
      if (request.url === '/models') {
        let result;
        try {
          result = await fetch(modelsUrl, {
            headers: authorization(apiKey), redirect: 'error', signal: AbortSignal.timeout(5000)
          });
        } catch {
          return send(502, 'Could not reach the Rune Infer model list');
        }
        if (result.status === 401) return send(401, 'Rune Infer requires a valid API key. Enter it below and refresh.');
        if (!result.ok) return send(502, 'Rune Infer could not list its voice models');
        const { data } = await result.json();
        const models = data.filter(supportsLiveSpeech).map(model => model.id);
        response.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
        return response.end(JSON.stringify(models.sort()));
      }
      if (activeCall) return send(409, 'A call is already open');
      if (typeof body.model !== 'string' || !body.model.trim()) return send(400, 'Select a speech-to-speech model');
      return openCall(response, body.model, apiKey);
    }
    const session = activeCall;
    if (!session?.ready || session.socket.readyState !== WebSocket.OPEN) return send(409, 'Call is closed');
    if (request.url === '/audio') {
      const audio = await readBody(request, frameBytes);
      if (audio.length !== frameBytes) return send(400, 'Invalid PCM frame');
      if (activeCall !== session || session.socket.readyState !== WebSocket.OPEN) return send(409);
      if (session.socket.bufferedAmount >= frameBytes * maxBufferedFrames) return send(429);
      session.socket.send(JSON.stringify({ type: 'session.input_audio.append', audio: audio.toString('base64') }));
      return send(204);
    }
    if (request.url === '/hangup') {
      session.socket.send(JSON.stringify({ type: 'session.close' }));
      return send(204);
    }
    return send(404);
  } catch {
    if (!response.destroyed && !response.headersSent) send(400, 'Call request failed');
  }
});

function openBrowser(url) {
  const fallbackMessage = () => {
    if (!pageOpened) console.log('Open the full URL above in your browser if the call screen has not appeared.');
  };
  if (process.platform !== 'win32') {
    const launcher = spawn(process.platform === 'darwin' ? 'open' : 'xdg-open', [url], { stdio: 'ignore' });
    launcher.on('error', fallbackMessage);
    launcher.on('exit', code => { if (code !== 0) fallbackMessage(); });
    return;
  }

  let triedFallback = false;
  function openInstalledBrowser() {
    if (pageOpened || triedFallback) return;
    triedFallback = true;
    const directories = [process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA].filter(Boolean);
    const executable = directories.flatMap(dir => [
      join(dir, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      join(dir, 'Google', 'Chrome', 'Application', 'chrome.exe')
    ]).find(existsSync);
    if (!executable) return fallbackMessage();
    const browser = spawn(executable, [url], { stdio: 'ignore', windowsHide: false, detached: true });
    browser.on('error', fallbackMessage);
    browser.unref();
  }
  const launcher = spawn(
    join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe'),
    ['-NoLogo', '-NoProfile', '-NonInteractive', '-Command', 'Start-Process -FilePath $env:RUNE_VOICE_CALL_URL -ErrorAction Stop'],
    { env: { ...process.env, RUNE_VOICE_CALL_URL: url }, stdio: 'ignore', windowsHide: true }
  );
  launcher.on('error', openInstalledBrowser);
  launcher.on('exit', code => { if (code !== 0) openInstalledBrowser(); });
  setTimeout(openInstalledBrowser, 5000).unref();
  setTimeout(fallbackMessage, 10000).unref();
}

server.listen(0, '127.0.0.1', () => {
  const url = 'http://127.0.0.1:' + server.address().port + '/#' + token;
  console.log('Voice call screen: ' + url + '\nPress Ctrl+C to stop.');
  if (!process.argv.includes('--no-open')) openBrowser(url);
});

