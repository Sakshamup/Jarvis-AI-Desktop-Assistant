// ---------- DOM References ----------
const orb = document.getElementById("orb");
const orbWrap = orb ? orb.closest(".orb-wrap") : null;
const statusEl = document.getElementById("status");
const stateBadge = document.getElementById("stateBadge");
const chat = document.getElementById("chat");
const input = document.getElementById("textInput");
const sendBtn = document.getElementById("sendBtn");
const micBtn = document.getElementById("micBtn");
const stopSpeakBtn = document.getElementById("stopSpeakBtn");
const handsBtn = document.getElementById("handsfree");
const screenBanner = document.getElementById("screenBanner");
const waveformCanvas = document.getElementById("waveform");
const waveCtx = waveformCanvas ? waveformCanvas.getContext("2d") : null;
const coreFxCanvas = document.getElementById("coreFx");
const coreFxCtx = coreFxCanvas ? coreFxCanvas.getContext("2d") : null;
const coreHudTag = document.querySelector(".core-hud-tag");
const teleAI = document.getElementById("teleAI");
const teleVoice = document.getElementById("teleVoice");
const teleScreen = document.getElementById("teleScreen");

const sidebar = document.getElementById("sidebar");
const navBackdrop = document.getElementById("navBackdrop");
const navOpenBtn = document.getElementById("navOpenBtn");
const navCloseBtn = document.getElementById("navCloseBtn");
const navItems = document.querySelectorAll(".nav-item[data-view]");
const viewTitle = document.getElementById("viewTitle");
const settingsShortcut = document.getElementById("settingsShortcut");
const connPill = document.getElementById("connPill");
const connText = document.getElementById("connText");
const voiceReadyPill = document.getElementById("voiceReadyPill");
const groqHintPill = document.getElementById("groqHintPill");

const clearChatBtn = document.getElementById("clearChatBtn");
const startFreshBtn = document.getElementById("startFreshBtn");
const clearScreenCtxBtn = document.getElementById("clearScreenCtxBtn");
const clearBackendMemBtn = document.getElementById("clearBackendMemBtn");
const memSavedChatsCount = document.getElementById("memSavedChatsCount");
const newChatBtn = document.getElementById("newChatBtn");
const convSearch = document.getElementById("convSearch");
const convList = document.getElementById("convList");
const activeChatTitle = document.getElementById("activeChatTitle");
const archiveNotice = document.getElementById("archiveNotice");
const convCountEl = document.getElementById("convCount");
const screenDetailState = document.getElementById("screenDetailState");
const statBackend = document.getElementById("statBackend");
const statFrontend = document.getElementById("statFrontend");
const statUptime = document.getElementById("statUptime");
const statWake = document.getElementById("statWake");
const statScreen = document.getElementById("statScreen");
const statMic = document.getElementById("statMic");
const statSTT = document.getElementById("statSTT");
const statTTS = document.getElementById("statTTS");
const statPlayback = document.getElementById("statPlayback");
const statActiveAI = document.getElementById("statActiveAI");
const statGroq = document.getElementById("statGroq");
const statQwen = document.getElementById("statQwen");
const statFallback = document.getElementById("statFallback");
const statScreenPerm = document.getElementById("statScreenPerm");
const statScreenOCR = document.getElementById("statScreenOCR");
const statScreenCV = document.getElementById("statScreenCV");
const statScreenVLM = document.getElementById("statScreenVLM");
const statMCP = document.getElementById("statMCP");
const statMCPServer = document.getElementById("statMCPServer");
const statMCPTools = document.getElementById("statMCPTools");
const statCPU = document.getElementById("statCPU");
const statRAM = document.getElementById("statRAM");
const statAvailRAM = document.getElementById("statAvailRAM");
const statProcRAM = document.getElementById("statProcRAM");
const statLastRefresh = document.getElementById("statLastRefresh");
const statOverallBadge = document.getElementById("statOverallBadge");
const refreshStatusBtn = document.getElementById("refreshStatusBtn");
const badgeCore = document.getElementById("badgeCore");
const badgeAI = document.getElementById("badgeAI");
const badgeVoice = document.getElementById("badgeVoice");
const badgeScreen = document.getElementById("badgeScreen");
const badgeMCP = document.getElementById("badgeMCP");
const badgeResources = document.getElementById("badgeResources");
const diagLogList = document.getElementById("diagLogList");
const prefTheme = document.getElementById("prefTheme");
const prefAccent = document.getElementById("prefAccent");
const prefOrbIntensity = document.getElementById("prefOrbIntensity");
const prefFontScale = document.getElementById("prefFontScale");
const prefWaveform = document.getElementById("prefWaveform");
const prefReducedMotion = document.getElementById("prefReducedMotion");
const prefHighContrast = document.getElementById("prefHighContrast");
const prefVoiceMode = document.getElementById("prefVoiceMode");
const prefBrowserVoice = document.getElementById("prefBrowserVoice");
const prefLanguage = document.getElementById("prefLanguage");
const prefSpeechRate = document.getElementById("prefSpeechRate");
const prefSpeechRateVal = document.getElementById("prefSpeechRateVal");
const prefSpeechVolume = document.getElementById("prefSpeechVolume");
const prefSpeechVolumeVal = document.getElementById("prefSpeechVolumeVal");
const prefBeep = document.getElementById("prefBeep");
const previewVoiceBtn = document.getElementById("previewVoiceBtn");
const prefFollowUp = document.getElementById("prefFollowUp");
const prefEnterToSend = document.getElementById("prefEnterToSend");
const prefShortcuts = document.getElementById("prefShortcuts");
const prefTimestamps = document.getElementById("prefTimestamps");
const prefCompactChat = document.getElementById("prefCompactChat");
const prefAIPrimary = document.getElementById("prefAIPrimary");
const prefAIFallback = document.getElementById("prefAIFallback");
const prefAIModel = document.getElementById("prefAIModel");
const exportPrefsBtn = document.getElementById("exportPrefsBtn");
const importPrefsBtn = document.getElementById("importPrefsBtn");
const importPrefsFile = document.getElementById("importPrefsFile");
const settingsFeedback = document.getElementById("settingsFeedback");
const resetPrefsBtn = document.getElementById("resetPrefsBtn");

// ---------- Tunable Audio & Conversation Constants ----------
const SILENCE_MS = 1300;
const MAX_WAIT_MS = 6000;
const FOLLOWUP_WAIT_MS = 7000;
const MAX_RECORD_MS = 15000;
const MAX_FOLLOWUPS = 10;
const END_RE = /\b(bye|goodbye|good bye|that'?s all|thats all|that is all|stop listening|never ?mind|thanks|thank you|dhanyavaad|shukriya|bas)\b/i;

// ---------- Application State ----------
let currentState = "idle";
let working = false;
let backendOnline = true;
let mediaRecorder = null;
let stream = null;
let chunks = [];
let handsFree = false;
let wakePaused = true;
let lastWakeCount = 0;
let audioCtx = null;
let silenceTimer = null;
let pollTimer = null;
let polling = false;

let autoRecording = false;
let followUpMode = false;
let lastSpoke = false;
let discardNext = false;
let voiceTurn = false;
let endAfterSpeech = false;
let followUps = 0;
let followToken = 0;
let liveMicLevel = 0;
let liveSpeakLevel = 0;
let smoothedAudioLevel = 0;
let speakAnalyser = null;
let speakSource = null;
let speakBuf = null;
let waveRaf = null;
const WAVE_BARS = 36;
const smoothedBars = new Float32Array(WAVE_BARS).fill(3);

// ---------- Local UI Preferences (v3) ----------
const PREFS_KEY = "jarvis_ui_prefs_v3";
const DEFAULT_PREFS = {
  theme: "midnight",
  accent: "cyan",
  orbIntensity: "normal",
  fontScale: "normal",
  waveform: true,
  reducedMotion: false,
  highContrast: false,
  voiceMode: "auto",
  browserVoice: "",
  language: "en-IN",
  speechRate: 1.0,
  speechVolume: 1.0,
  beep: true,
  autoFollowUp: true,
  enterToSend: true,
  shortcutsEnabled: true,
  timestamps: true,
  compactChat: false,
};
const PREF_ENUMS = {
  theme: ["midnight", "obsidian", "aurora"],
  accent: ["cyan", "blue", "violet", "emerald"],
  orbIntensity: ["subtle", "normal", "vivid"],
  fontScale: ["compact", "normal", "large"],
  voiceMode: ["auto", "browser"],
  language: ["en-IN", "en-US", "en-GB"],
};
const FONT_SCALE_PX = { compact: "14px", normal: "16px", large: "18px" };
const prefs = { ...DEFAULT_PREFS };

function validatePrefsObject(candidate, strict = false) {
  if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) {
    return { ok: false, error: "Preferences must be a JSON object." };
  }
  const out = {};
  const allowedKeys = new Set(Object.keys(DEFAULT_PREFS));
  for (const [k, v] of Object.entries(candidate)) {
    if (!allowedKeys.has(k)) {
      if (strict) return { ok: false, error: `Unsupported preference key: ${k}` };
      continue;
    }
    if (PREF_ENUMS[k]) {
      if (!PREF_ENUMS[k].includes(v)) {
        if (strict) return { ok: false, error: `Invalid value for ${k}` };
        continue;
      }
      out[k] = v;
    } else if (k === "speechRate") {
      if (typeof v !== "number" || v < 0.8 || v > 1.3) {
        if (strict) return { ok: false, error: "speechRate must be between 0.8 and 1.3." };
        continue;
      }
      out[k] = Math.round(v * 100) / 100;
    } else if (k === "speechVolume") {
      if (typeof v !== "number" || v < 0.2 || v > 1.0) {
        if (strict) return { ok: false, error: "speechVolume must be between 0.2 and 1.0." };
        continue;
      }
      out[k] = Math.round(v * 100) / 100;
    } else if (k === "browserVoice") {
      if (typeof v !== "string" || v.length > 120) {
        if (strict) return { ok: false, error: "browserVoice must be a valid string." };
        continue;
      }
      out[k] = v;
    } else {
      if (typeof v !== "boolean") {
        if (strict) return { ok: false, error: `${k} must be a boolean.` };
        continue;
      }
      out[k] = v;
    }
  }
  return { ok: true, values: out };
}

function loadPrefs() {
  try {
    const raw = localStorage.getItem(PREFS_KEY)
      || localStorage.getItem("jarvis_ui_prefs_v2")
      || localStorage.getItem("jarvis_ui_prefs_v1");
    if (raw) {
      const parsed = JSON.parse(raw);
      const res = validatePrefsObject(parsed, false);
      if (res.ok) Object.assign(prefs, res.values);
    }
  } catch { /* ignore malformed storage */ }
}

function savePrefs() {
  try { localStorage.setItem(PREFS_KEY, JSON.stringify(prefs)); } catch { /* ignore */ }
}

function populateBrowserVoices() {
  if (!prefBrowserVoice || !("speechSynthesis" in window)) return;
  const voices = speechSynthesis.getVoices();
  const prev = prefs.browserVoice || "";
  prefBrowserVoice.innerHTML = "";
  const defOpt = document.createElement("option");
  defOpt.value = "";
  defOpt.textContent = "System Default";
  prefBrowserVoice.appendChild(defOpt);
  for (const v of voices.slice(0, 40)) {
    const opt = document.createElement("option");
    opt.value = v.name;
    opt.textContent = `${v.name} (${v.lang})`;
    prefBrowserVoice.appendChild(opt);
  }
  prefBrowserVoice.value = prev;
}

function applyPrefs() {
  if (prefTheme) prefTheme.value = prefs.theme;
  if (prefAccent) prefAccent.value = prefs.accent;
  if (prefOrbIntensity) prefOrbIntensity.value = prefs.orbIntensity;
  if (prefFontScale) prefFontScale.value = prefs.fontScale;
  if (prefWaveform) prefWaveform.checked = prefs.waveform;
  if (prefReducedMotion) prefReducedMotion.checked = prefs.reducedMotion;
  if (prefHighContrast) prefHighContrast.checked = prefs.highContrast;
  if (prefVoiceMode) prefVoiceMode.value = prefs.voiceMode;
  if (prefBrowserVoice) prefBrowserVoice.value = prefs.browserVoice;
  if (prefLanguage) prefLanguage.value = prefs.language;
  if (prefSpeechRate) prefSpeechRate.value = String(prefs.speechRate);
  if (prefSpeechRateVal) prefSpeechRateVal.textContent = `${prefs.speechRate.toFixed(2).replace(/0$/, "")}x`;
  if (prefSpeechVolume) prefSpeechVolume.value = String(prefs.speechVolume);
  if (prefSpeechVolumeVal) prefSpeechVolumeVal.textContent = `${Math.round(prefs.speechVolume * 100)}%`;
  if (prefBeep) prefBeep.checked = prefs.beep;
  if (prefFollowUp) prefFollowUp.checked = prefs.autoFollowUp;
  if (prefEnterToSend) prefEnterToSend.checked = prefs.enterToSend;
  if (prefShortcuts) prefShortcuts.checked = prefs.shortcutsEnabled;
  if (prefTimestamps) prefTimestamps.checked = prefs.timestamps;
  if (prefCompactChat) prefCompactChat.checked = prefs.compactChat;

  document.body.dataset.theme = prefs.theme;
  document.body.dataset.accent = prefs.accent;
  document.body.dataset.orbIntensity = prefs.orbIntensity;
  document.documentElement.style.fontSize = FONT_SCALE_PX[prefs.fontScale] || "16px";
  document.body.classList.toggle("force-reduced-motion", !!prefs.reducedMotion);
  document.body.classList.toggle("high-contrast", !!prefs.highContrast);
  document.body.classList.toggle("hide-timestamps", !prefs.timestamps);
  document.body.classList.toggle("compact-chat", !!prefs.compactChat);
  updateWaveformLoop();
}

let feedbackTimer = null;
function showSettingsFeedback(msg) {
  if (!settingsFeedback) return;
  settingsFeedback.textContent = msg;
  clearTimeout(feedbackTimer);
  feedbackTimer = setTimeout(() => {
    if (settingsFeedback) settingsFeedback.textContent = "";
  }, 3000);
}

loadPrefs();
populateBrowserVoices();
if ("speechSynthesis" in window && "onvoiceschanged" in speechSynthesis) {
  speechSynthesis.onvoiceschanged = populateBrowserVoices;
}
applyPrefs();

// ---------- Central Assistant State Management ----------
const STATE_LABELS = {
  idle: "IDLE",
  listening: "LISTENING",
  thinking: "THINKING",
  speaking: "SPEAKING",
  waiting: "AWAITING CONFIRMATION",
  error: "ERROR",
  offline: "OFFLINE",
};

const idleText = () => (handsFree ? 'Say "Hey Jarvis" or tap the orb' : "Tap the orb and speak");

function setState(state, text) {
  currentState = state;
  orb.className = state;
  if (orbWrap) {
    orbWrap.dataset.state = state;
    if (state !== "listening" && state !== "speaking") {
      orbWrap.style.setProperty("--orb-scale", "1");
    }
  }
  stateBadge.className = `state-badge ${state}`;
  stateBadge.textContent = STATE_LABELS[state] || state.toUpperCase();
  statusEl.textContent = text;

  const isSpeaking = state === "speaking";
  stopSpeakBtn.classList.toggle("hidden", !isSpeaking);
  sendBtn.disabled = working && !isSpeaking;
  input.disabled = state === "offline";

  if (handsFree) {
    if (state === "idle" || state === "waiting") resumeWake();
    else pauseWake();
  }
  updateWaveformLoop();
}

function goIdle(text) {
  if (!backendOnline) {
    setState("offline", "Backend unreachable. Retrying connection...");
    return;
  }
  setState("idle", text || idleText());
}

function setScreenActive(active) {
  screenBanner.classList.toggle("hidden", !active);
  if (screenDetailState) screenDetailState.textContent = active ? "Active" : "Idle";
  if (statScreen) statScreen.textContent = active ? "Active" : "Idle";
  if (teleScreen) teleScreen.textContent = active ? "Active" : "Guarded";
}

function endConversation() {
  voiceTurn = false;
  followUps = 0;
}

// ---------- Waveform Visualization (Respects reduced motion & hidden tab) ----------
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

function _sampleSpeakLevel() {
  if (!speakAnalyser || !speakBuf) return 0;
  speakAnalyser.getByteTimeDomainData(speakBuf);
  let sum = 0;
  for (let i = 0; i < speakBuf.length; i++) {
    const x = (speakBuf[i] - 128) / 128;
    sum += x * x;
  }
  return Math.sqrt(sum / speakBuf.length);
}

function drawCoreParticles(ts, noMotion, audioAmp) {
  if (!coreFxCtx || !coreFxCanvas) return;
  const w = coreFxCanvas.width;
  const h = coreFxCanvas.height;
  coreFxCtx.clearRect(0, 0, w, h);
  if (currentState === "offline" || noMotion) return;

  const cx = w / 2;
  const cy = h / 2;
  const speed = currentState === "thinking" ? 0.0018 : currentState === "listening" || currentState === "speaking" ? 0.0012 : 0.00045;
  const colorMap = {
    idle: "rgba(0, 229, 255, 0.45)",
    listening: "rgba(16, 185, 129, 0.72)",
    thinking: "rgba(139, 92, 246, 0.75)",
    speaking: "rgba(245, 158, 11, 0.72)",
    waiting: "rgba(245, 158, 11, 0.55)",
    error: "rgba(239, 68, 68, 0.65)",
  };
  coreFxCtx.fillStyle = colorMap[currentState] || colorMap.idle;
  const audioBoost = audioAmp > 0 ? Math.min(8, audioAmp * 35) : 0;
  const count = 14;
  for (let i = 0; i < count; i++) {
    const angle = ts * speed * (i % 2 === 0 ? 1 : -0.75) + (i * Math.PI * 2) / count;
    const radius = 92 + (i % 3) * 10 + audioBoost + Math.sin(ts * 0.002 + i) * 3;
    const x = cx + Math.cos(angle) * radius;
    const y = cy + Math.sin(angle) * radius;
    const r = i % 3 === 0 ? 2.1 : 1.4;
    coreFxCtx.beginPath();
    coreFxCtx.arc(x, y, r, 0, Math.PI * 2);
    coreFxCtx.fill();
  }
}

function drawWaveform(ts = 0) {
  const noMotion = reducedMotion.matches || prefs.reducedMotion;
  if (currentState === "speaking") {
    liveSpeakLevel = speakAnalyser ? _sampleSpeakLevel() : 0;
  } else {
    liveSpeakLevel = 0;
  }

  const rawAudio = currentState === "listening" ? liveMicLevel : currentState === "speaking" ? liveSpeakLevel : 0;
  smoothedAudioLevel += (rawAudio - smoothedAudioLevel) * (noMotion ? 1 : 0.24);
  if (orbWrap && !noMotion) {
    if (currentState === "listening" || currentState === "speaking") {
      const s = 1 + (smoothedAudioLevel > 0 ? Math.min(0.11, smoothedAudioLevel * 0.45) : 0.02);
      const glow = 0.22 + (smoothedAudioLevel > 0 ? Math.min(0.55, smoothedAudioLevel * 1.4) : 0.08);
      orbWrap.style.setProperty("--orb-scale", s.toFixed(3));
      orbWrap.style.setProperty("--orb-glow", glow.toFixed(3));
    } else {
      orbWrap.style.setProperty("--orb-glow", "0.22");
    }
  }

  drawCoreParticles(ts, noMotion, smoothedAudioLevel);
  if (!waveCtx || !waveformCanvas) return;
  const w = waveformCanvas.width;
  const h = waveformCanvas.height;
  waveCtx.clearRect(0, 0, w, h);

  if (!prefs.waveform || currentState === "offline") {
    waveRaf = null;
    return;
  }

  const gap = w / WAVE_BARS;
  const mid = h / 2;
  const t = ts * 0.004;

  const colorMap = {
    idle: "rgba(56, 189, 248, 0.35)",
    listening: "rgba(0, 229, 255, 0.85)",
    thinking: "rgba(139, 92, 246, 0.78)",
    speaking: "rgba(245, 158, 11, 0.88)",
    waiting: "rgba(245, 158, 11, 0.65)",
    error: "rgba(239, 68, 68, 0.7)",
  };
  waveCtx.fillStyle = colorMap[currentState] || colorMap.idle;

  for (let i = 0; i < WAVE_BARS; i++) {
    let target = 3;
    if (currentState === "listening") {
      // Real microphone AnalyserNode RMS when available, else subtle waiting ripple
      const base = liveMicLevel > 0 ? Math.min(1, liveMicLevel * 9) : 0.16;
      target = 4 + base * (h * 0.75) * (0.45 + 0.55 * Math.abs(Math.sin(t * 2.1 + i * 0.45)));
    } else if (currentState === "speaking") {
      // Real Edge TTS AnalyserNode RMS when available, else honest activity animation for browserSpeak
      const base = liveSpeakLevel > 0 ? Math.min(1, liveSpeakLevel * 7) : 0.45;
      target = 5 + base * (h * 0.72) * Math.abs(Math.sin(t * 2.6 + i * 0.38));
    } else if (currentState === "thinking") {
      target = 4 + (h * 0.34) * (0.5 + 0.5 * Math.sin(t * 2.4 - i * 0.4));
    } else if (currentState === "waiting") {
      target = 4 + 6 * (0.5 + 0.5 * Math.sin(t * 1.2));
    } else if (currentState === "idle" && !noMotion) {
      target = 3 + 3 * Math.sin(t * 0.7 + i * 0.3);
    }

    smoothedBars[i] += (target - smoothedBars[i]) * (noMotion ? 1 : 0.28);
    const bh = Math.max(3, Math.min(h - 4, smoothedBars[i]));
    const x = Math.round(i * gap + gap * 0.25);
    const bw = Math.max(3, Math.floor(gap * 0.5));
    waveCtx.fillRect(x, Math.round(mid - bh / 2), bw, Math.round(bh));
  }

  if (!document.hidden && !noMotion && currentState !== "error") {
    waveRaf = requestAnimationFrame(drawWaveform);
  } else {
    waveRaf = null;
  }
}

function updateWaveformLoop() {
  if (waveRaf) {
    cancelAnimationFrame(waveRaf);
    waveRaf = null;
  }
  if (!document.hidden) {
    waveRaf = requestAnimationFrame(drawWaveform);
  }
}

document.addEventListener("visibilitychange", () => {
  document.body.classList.toggle("tab-hidden", document.hidden);
  if (document.hidden && waveRaf) {
    cancelAnimationFrame(waveRaf);
    waveRaf = null;
  } else if (!document.hidden) {
    updateWaveformLoop();
  }
});
if (reducedMotion.addEventListener) {
  reducedMotion.addEventListener("change", updateWaveformLoop);
}

// ---------- Chat Persistence & Safe Rendering ----------
const CONV_STORE_KEY = "jarvis_conversations_v1";
const MAX_CONVS = 30;
const MAX_MSGS_PER_CONV = 80;
let convStore = { version: 1, activeId: null, conversations: [] };
let viewingArchive = false;

function _genId() {
  return "c_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 6);
}

function _makeNewConv() {
  const now = Date.now();
  return { id: _genId(), title: "New Chat", createdAt: now, updatedAt: now, messages: [] };
}

function loadConvStore() {
  try {
    const raw = localStorage.getItem(CONV_STORE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && parsed.version === 1 && Array.isArray(parsed.conversations)) {
        convStore.conversations = parsed.conversations
          .filter((c) => c && typeof c.id === "string" && Array.isArray(c.messages))
          .slice(0, MAX_CONVS);
        convStore.activeId = parsed.activeId || null;
      }
    }
  } catch {
    convStore = { version: 1, activeId: null, conversations: [] };
  }
  if (!convStore.conversations.length || !getActiveConv()) {
    const fresh = _makeNewConv();
    convStore.conversations.unshift(fresh);
    convStore.activeId = fresh.id;
  }
}

function saveConvStore() {
  try {
    convStore.conversations.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    if (convStore.conversations.length > MAX_CONVS) {
      convStore.conversations = convStore.conversations.slice(0, MAX_CONVS);
    }
    localStorage.setItem(CONV_STORE_KEY, JSON.stringify(convStore));
  } catch { /* ignore storage quota or disabled storage */ }
}

function getActiveConv() {
  return convStore.conversations.find((c) => c.id === convStore.activeId) || null;
}

function copyText(text, btn) {
  const done = () => {
    if (!btn) return;
    const prev = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = prev; }, 1200);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(() => {});
  } else {
    done();
  }
}

function _appendInlineFormatted(el, text) {
  // Safe inline parser for `code` and **bold** using textContent only
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      const code = document.createElement("code");
      code.textContent = part.slice(1, -1);
      el.appendChild(code);
    } else if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      el.appendChild(strong);
    } else {
      el.appendChild(document.createTextNode(part));
    }
  }
}

function renderSafeContent(container, text) {
  const body = document.createElement("div");
  body.className = "msg-body";
  const segments = String(text || "").split(/(```[\s\S]*?```)/g);

  for (const seg of segments) {
    if (!seg) continue;
    if (seg.startsWith("```") && seg.endsWith("```")) {
      const inner = seg.slice(3, -3);
      const nl = inner.indexOf("\n");
      const lang = nl > -1 ? inner.slice(0, nl).trim() : "";
      const codeText = (nl > -1 ? inner.slice(nl + 1) : inner).replace(/\n$/, "");

      const wrap = document.createElement("div");
      wrap.className = "code-block";
      const head = document.createElement("div");
      head.className = "code-header";
      const langSpan = document.createElement("span");
      langSpan.textContent = lang || "code";
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-btn";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => copyText(codeText, copyBtn));
      head.append(langSpan, copyBtn);

      const pre = document.createElement("pre");
      const codeEl = document.createElement("code");
      codeEl.textContent = codeText;
      pre.appendChild(codeEl);
      wrap.append(head, pre);
      body.appendChild(wrap);
      continue;
    }

    const lines = seg.split("\n");
    let ul = null;
    for (const line of lines) {
      const bullet = line.match(/^\s*[-*]\s+(.+)$/);
      if (bullet) {
        if (!ul) {
          ul = document.createElement("ul");
          body.appendChild(ul);
        }
        const li = document.createElement("li");
        _appendInlineFormatted(li, bullet[1]);
        ul.appendChild(li);
      } else {
        ul = null;
        if (line.trim()) {
          const p = document.createElement("p");
          _appendInlineFormatted(p, line);
          body.appendChild(p);
        }
      }
    }
  }
  container.appendChild(body);
}

function _renderMessageEl(msg) {
  const div = document.createElement("div");
  div.className = `msg ${msg.who}${msg.unsure ? " unsure" : ""}${msg.isError ? " error" : ""}`;
  renderSafeContent(div, msg.text);

  const footer = document.createElement("div");
  footer.className = "msg-footer";
  const meta = document.createElement("span");
  meta.className = "msg-meta";
  meta.textContent = `${msg.who === "user" ? "You" : "Jarvis"} · ${msg.time || ""}`;
  footer.appendChild(meta);

  if (msg.who === "jarvis") {
    const cBtn = document.createElement("button");
    cBtn.type = "button";
    cBtn.className = "copy-btn";
    cBtn.textContent = "Copy";
    cBtn.setAttribute("aria-label", "Copy response");
    cBtn.addEventListener("click", () => copyText(msg.text, cBtn));
    footer.appendChild(cBtn);
  }
  div.appendChild(footer);
  return div;
}

let thinkingEl = null;
function showThinkingBubble() {
  hideThinkingBubble();
  const nearBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 60;
  thinkingEl = document.createElement("div");
  thinkingEl.className = "msg thinking-bubble";
  thinkingEl.textContent = "Jarvis is thinking";
  const dots = document.createElement("span");
  dots.className = "thinking-dots";
  dots.setAttribute("aria-hidden", "true");
  dots.innerHTML = "<span></span><span></span><span></span>";
  thinkingEl.appendChild(dots);
  chat.appendChild(thinkingEl);
  if (nearBottom) chat.scrollTop = chat.scrollHeight;
}

function hideThinkingBubble() {
  if (thinkingEl && thinkingEl.parentNode) {
    thinkingEl.parentNode.removeChild(thinkingEl);
  }
  thinkingEl = null;
}

function renderActiveConversation() {
  const conv = getActiveConv();
  chat.innerHTML = "";
  if (!conv) return;
  if (activeChatTitle) activeChatTitle.textContent = conv.title || "New Chat";
  if (archiveNotice) archiveNotice.classList.toggle("hidden", !viewingArchive);
  if (!conv.messages.length) {
    const empty = document.createElement("div");
    empty.className = "chat-empty-state";
    empty.textContent = "Ready. Ask anything, tap the orb, or say 'Hey Jarvis'.";
    chat.appendChild(empty);
  } else {
    for (const m of conv.messages) {
      chat.appendChild(_renderMessageEl(m));
    }
  }
  chat.scrollTop = chat.scrollHeight;
  if (convCountEl) convCountEl.textContent = String(conv.messages.length);
}

function renderConvList() {
  if (!convList) return;
  const q = (convSearch && convSearch.value ? convSearch.value : "").trim().toLowerCase();
  const items = convStore.conversations
    .slice()
    .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))
    .filter((c) => !q || (c.title || "").toLowerCase().includes(q)
      || c.messages.some((m) => (m.text || "").toLowerCase().includes(q)));

  convList.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "conv-empty";
    empty.textContent = q ? "No matching chats." : "No saved chats yet.";
    convList.appendChild(empty);
    return;
  }

  for (const c of items) {
    const row = document.createElement("div");
    row.className = `conv-item${c.id === convStore.activeId ? " active" : ""}`;
    row.setAttribute("role", "listitem");

    const title = document.createElement("span");
    title.className = "conv-title";
    title.textContent = c.title || "New Chat";
    title.title = c.title || "New Chat";
    row.addEventListener("click", () => selectConversation(c.id));

    const actions = document.createElement("div");
    actions.className = "conv-actions";

    const renBtn = document.createElement("button");
    renBtn.type = "button";
    renBtn.className = "conv-act-btn";
    renBtn.textContent = "✎";
    renBtn.title = "Rename conversation";
    renBtn.setAttribute("aria-label", "Rename conversation");
    renBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const next = window.prompt("Rename conversation:", c.title || "New Chat");
      if (next && next.trim()) {
        c.title = next.trim().slice(0, 48);
        c.updatedAt = Date.now();
        saveConvStore();
        renderConvList();
        if (c.id === convStore.activeId && activeChatTitle) activeChatTitle.textContent = c.title;
      }
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "conv-act-btn del";
    delBtn.textContent = "✕";
    delBtn.title = "Delete conversation";
    delBtn.setAttribute("aria-label", "Delete conversation");
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!window.confirm(`Delete "${c.title || "New Chat"}"?`)) return;
      convStore.conversations = convStore.conversations.filter((x) => x.id !== c.id);
      if (convStore.activeId === c.id) {
        if (!convStore.conversations.length) {
          const fresh = _makeNewConv();
          convStore.conversations.push(fresh);
          convStore.activeId = fresh.id;
        } else {
          convStore.activeId = convStore.conversations[0].id;
        }
        viewingArchive = getActiveConv().messages.length > 0;
        renderActiveConversation();
      }
      saveConvStore();
      renderConvList();
    });

    actions.append(renBtn, delBtn);
    row.append(title, actions);
    convList.appendChild(row);
  }
}

function selectConversation(id) {
  if (working) return;
  const target = convStore.conversations.find((c) => c.id === id);
  if (!target) return;
  convStore.activeId = id;
  viewingArchive = target.messages.length > 0;
  saveConvStore();
  renderActiveConversation();
  renderConvList();
  switchView("home");
}

function startNewChat() {
  if (working) return;
  const cur = getActiveConv();
  if (cur && cur.messages.length === 0) {
    viewingArchive = false;
    renderActiveConversation();
    switchView("home");
    return;
  }
  saveConvStore();
  const fresh = _makeNewConv();
  convStore.conversations.unshift(fresh);
  convStore.activeId = fresh.id;
  viewingArchive = false;
  endConversation();
  saveConvStore();
  renderActiveConversation();
  renderConvList();
  switchView("home");
  goIdle();
}

function addMessage(text, who, unsure = false, isError = false) {
  const nearBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 60;
  const nowStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const msg = { who, text: String(text || ""), unsure: !!unsure, isError: !!isError, time: nowStr };

  const conv = getActiveConv();
  if (conv) {
    conv.messages.push(msg);
    if (conv.messages.length > MAX_MSGS_PER_CONV) {
      conv.messages = conv.messages.slice(-MAX_MSGS_PER_CONV);
    }
    if (who === "user" && (!conv.title || conv.title === "New Chat")) {
      const cleanTitle = msg.text.replace(/\s+/g, " ").trim();
      conv.title = cleanTitle.length > 36 ? cleanTitle.slice(0, 36) + "…" : (cleanTitle || "New Chat");
      if (activeChatTitle) activeChatTitle.textContent = conv.title;
    }
    conv.updatedAt = Date.now();
    saveConvStore();
    renderConvList();
  }

  const emptyEl = chat.querySelector(".chat-empty-state");
  if (emptyEl) emptyEl.remove();
  chat.appendChild(_renderMessageEl(msg));
  if (nearBottom) {
    chat.scrollTop = chat.scrollHeight;
  }
  if (convCountEl) convCountEl.textContent = String(conv ? conv.messages.length : chat.children.length);
}

// ---------- Navigation ----------
const VIEW_TITLES = {
  home: "JARVIS",
  conversations: "CONVERSATIONS",
  memory: "PERSONAL MEMORY",
  screen: "SCREEN AWARENESS",
  status: "SYSTEM STATUS",
  settings: "SETTINGS",
};

function closeMobileNav(restoreFocus = false) {
  const wasOpen = sidebar.classList.contains("open");
  sidebar.classList.remove("open");
  navBackdrop.classList.add("hidden");
  if (restoreFocus && wasOpen && navOpenBtn) navOpenBtn.focus();
}

function switchView(viewName) {
  navItems.forEach((btn) => btn.classList.toggle("active", btn.dataset.view === viewName));
  document.querySelectorAll(".view").forEach((v) => {
    const match = v.id === `view-${viewName}`;
    v.classList.toggle("hidden", !match);
    v.classList.toggle("active", match);
  });
  viewTitle.textContent = VIEW_TITLES[viewName] || "JARVIS";
  closeMobileNav();
  if (viewName === "status") refreshHealthStatus();
  if (viewName === "memory" && memSavedChatsCount) {
    const n = convStore.conversations.length;
    memSavedChatsCount.textContent = `${n} chat${n === 1 ? "" : "s"} in localStorage`;
  }
}

navItems.forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));
if (settingsShortcut) settingsShortcut.addEventListener("click", () => switchView("settings"));
if (navOpenBtn) navOpenBtn.addEventListener("click", () => {
  sidebar.classList.add("open");
  navBackdrop.classList.remove("hidden");
  if (navCloseBtn) navCloseBtn.focus();
});
if (navCloseBtn) navCloseBtn.addEventListener("click", () => closeMobileNav(true));
if (navBackdrop) navBackdrop.addEventListener("click", () => closeMobileNav(true));

// ---------- Wake Word Control ----------
async function wakeCall(path) {
  try {
    const r = await fetch(path, { method: "POST" });
    return await r.json();
  } catch { return null; }
}

async function pauseWake() {
  if (wakePaused) return;
  wakePaused = true;
  await wakeCall("/wake/pause");
}

async function resumeWake() {
  if (!wakePaused) return;
  wakePaused = false;
  const s = await wakeCall("/wake/resume");
  if (s) lastWakeCount = s.count;
}

function beep(freq = 880, gain = 0.08) {
  if (!prefs.beep || !audioCtx) return Promise.resolve();
  return new Promise((resolve) => {
    try {
      const o = audioCtx.createOscillator();
      const g = audioCtx.createGain();
      o.frequency.value = freq;
      g.gain.value = gain;
      o.connect(g);
      g.connect(audioCtx.destination);
      o.start();
      o.stop(audioCtx.currentTime + 0.12);
    } catch { /* no beep */ }
    setTimeout(resolve, 300);
  });
}

async function onWake() {
  if (working) return;
  await pauseWake();
  stopSpeaking();
  endConversation();
  await beep();
  startRecording(true, MAX_WAIT_MS);
}

async function pollWake() {
  if (!handsFree || polling || wakePaused || working || currentState !== "idle") return;
  polling = true;
  try {
    const s = await (await fetch("/wake/status")).json();
    if (!s.running) {
      turnOffHandsFree();
      statusEl.textContent = "Wake listener stopped" + (s.error ? ": " + s.error : ".");
      return;
    }
    if (s.count > lastWakeCount) {
      lastWakeCount = s.count;
      await onWake();
    }
  } catch { /* server busy */ }
  finally { polling = false; }
}

function turnOffHandsFree() {
  handsFree = false;
  followToken++;
  endConversation();
  clearInterval(pollTimer);
  handsBtn.textContent = "Hands-free: OFF";
  handsBtn.classList.remove("on");
  wakePaused = true;
  wakeCall("/wake/pause");
  goIdle();
}

handsBtn.addEventListener("click", async () => {
  if (handsFree) { turnOffHandsFree(); return; }
  audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
  await audioCtx.resume();
  let s = null;
  try { s = await (await fetch("/wake/status")).json(); } catch { /* handled below */ }
  if (!s || !s.running) {
    goIdle("Wake word isn't running" + (s && s.error ? ": " + s.error : ". Check the server terminal."));
    return;
  }
  handsFree = true;
  handsBtn.textContent = "Hands-free: ON";
  handsBtn.classList.add("on");
  wakePaused = true;
  await resumeWake();
  goIdle();
  pollTimer = setInterval(pollWake, 400);
});

// ---------- Text to Speech (Edge TTS + Browser Fallback) ----------
let currentAudio = null;
let speakToken = 0;
let ttsAbort = null;

function _cleanupSpeakAnalyser() {
  liveSpeakLevel = 0;
  if (speakSource) {
    try { speakSource.disconnect(); } catch { /* ignore */ }
    speakSource = null;
  }
  if (speakAnalyser) {
    try { speakAnalyser.disconnect(); } catch { /* ignore */ }
    speakAnalyser = null;
  }
  speakBuf = null;
}

function stopSpeaking() {
  speakToken++;
  followToken++;
  if (ttsAbort) {
    ttsAbort.abort();
    ttsAbort = null;
  }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  if (currentAudio) {
    currentAudio.pause();
    currentAudio = null;
  }
  _cleanupSpeakAnalyser();
}

function afterSpeech() {
  if (handsFree && voiceTurn && prefs.autoFollowUp && !endAfterSpeech && followUps < MAX_FOLLOWUPS) {
    followUps++;
    const t = followToken;
    setTimeout(() => { if (t === followToken) startFollowUp(); }, 450);
  } else {
    endConversation();
    goIdle();
  }
}

async function startFollowUp() {
  if (!handsFree || working) { endConversation(); goIdle(); return; }
  startRecording(true, FOLLOWUP_WAIT_MS, true);
}

function browserSpeak(text) {
  if (!("speechSynthesis" in window)) { afterSpeech(); return; }
  const u = new SpeechSynthesisUtterance(text.replace(/[*_`#]/g, ""));
  u.rate = prefs.speechRate || 1.0;
  u.volume = prefs.speechVolume ?? 1.0;
  u.lang = prefs.language || "en-IN";
  if (prefs.browserVoice) {
    const match = speechSynthesis.getVoices().find((v) => v.name === prefs.browserVoice);
    if (match) u.voice = match;
  }
  u.onstart = () => setState("speaking", "Jarvis is speaking... (tap orb or Stop to interrupt)");
  u.onend = () => afterSpeech();
  u.onerror = () => afterSpeech();
  speechSynthesis.speak(u);
}

async function speak(text) {
  stopSpeaking();
  if (prefs.voiceMode === "browser") {
    browserSpeak(text);
    return;
  }
  const token = speakToken;
  ttsAbort = new AbortController();
  setState("thinking", "Preparing voice...");
  try {
    const res = await fetch("/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: ttsAbort.signal,
    });
    if (!res.ok) throw new Error("TTS error " + res.status);
    const blob = await res.blob();
    if (token !== speakToken) return;

    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audio.volume = prefs.speechVolume ?? 1.0;
    audio.playbackRate = prefs.speechRate || 1.0;
    currentAudio = audio;
    if (audioCtx && audioCtx.state === "running") {
      try {
        speakSource = audioCtx.createMediaElementSource(audio);
        speakAnalyser = audioCtx.createAnalyser();
        speakAnalyser.fftSize = 256;
        speakBuf = new Uint8Array(speakAnalyser.fftSize);
        speakSource.connect(speakAnalyser);
        speakAnalyser.connect(audioCtx.destination);
      } catch { _cleanupSpeakAnalyser(); }
    }
    audio.onended = () => {
      URL.revokeObjectURL(url);
      _cleanupSpeakAnalyser();
      if (token === speakToken) {
        currentAudio = null;
        afterSpeech();
      }
    };
    await audio.play();
    if (token === speakToken) setState("speaking", "Jarvis is speaking... (tap orb or Stop to interrupt)");
  } catch (err) {
    if (err.name === "AbortError" || token !== speakToken) return;
    console.warn("Edge TTS failed, using browser voice:", err);
    recordClientDiag("tts", "warn", "Edge TTS unavailable; using browser fallback");
    browserSpeak(text);
  }
}

stopSpeakBtn.addEventListener("click", () => {
  stopSpeaking();
  endConversation();
  goIdle("Speech stopped.");
});

// ---------- Chat Dispatch ----------
const CONFIRM_REPLY_RE = /\bsay yes or no\b/i;

async function ask(text, uncertain = false) {
  viewingArchive = false;
  if (archiveNotice) archiveNotice.classList.add("hidden");
  addMessage(text, "user", uncertain);
  setState("thinking", "Thinking...");
  showThinkingBubble();
  endAfterSpeech = text.trim().split(/\s+/).length <= 5 && END_RE.test(text);

  let screenPolling = false;
  const screenPoll = setInterval(async () => {
    if (screenPolling) return;
    screenPolling = true;
    try {
      const s = await (await fetch("/screen/status")).json();
      setScreenActive(!!s.active);
      if (s.active) statusEl.textContent = "Analyzing screen...";
    } catch { /* ignore */ }
    finally { screenPolling = false; }
  }, 250);

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, uncertain }),
    });
    if (!res.ok) throw new Error(`Server error ${res.status}`);
    backendOnline = true;
    updateConnUI(true);

    const data = await res.json();
    hideThinkingBubble();
    addMessage(data.reply, "jarvis");

    if (CONFIRM_REPLY_RE.test(data.reply || "")) {
      setState("waiting", "Waiting for your confirmation (yes / no)...");
    }
    speak(data.reply);
  } catch (err) {
    hideThinkingBubble();
    addMessage("Sorry, something went wrong: " + err.message, "jarvis", false, true);
    endConversation();
    setState("error", "Request failed: " + err.message);
    setTimeout(() => { if (currentState === "error") goIdle(); }, 2500);
  } finally {
    hideThinkingBubble();
    clearInterval(screenPoll);
    setScreenActive(false);
  }
}

// ---------- Microphone Recording & VAD ----------
function watchSilence(waitMs) {
  const src = audioCtx.createMediaStreamSource(stream);
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  src.connect(analyser);
  const buf = new Uint8Array(analyser.fftSize);
  const t0 = performance.now();
  let spoke = false, lastVoice = t0, noise = 0.005;

  clearInterval(silenceTimer);
  silenceTimer = setInterval(() => {
    analyser.getByteTimeDomainData(buf);
    let sum = 0;
    for (const v of buf) { const x = (v - 128) / 128; sum += x * x; }
    const rms = Math.sqrt(sum / buf.length);
    liveMicLevel = rms;
    const now = performance.now();

    if (now - t0 < 400) {
      noise = Math.min(Math.max(noise, rms), 0.02);
      return;
    }
    if (rms > Math.max(0.03, noise * 2.5)) { spoke = true; lastVoice = now; }

    const quietFor = now - lastVoice;
    if ((spoke && quietFor > SILENCE_MS) || (!spoke && now - t0 > waitMs) || now - t0 > MAX_RECORD_MS) {
      clearInterval(silenceTimer);
      lastSpoke = spoke;
      liveMicLevel = 0;
      src.disconnect();
      stopRecording();
    }
  }, 100);
}

async function startRecording(auto = false, waitMs = MAX_WAIT_MS, followUp = false) {
  stopSpeaking();
  liveMicLevel = 0;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (statMic) statMic.textContent = "Granted";
  } catch (err) {
    if (statMic) statMic.textContent = "Blocked";
    endConversation();
    setState("error", "Mic blocked. Allow microphone access and try again.");
    setTimeout(() => { if (currentState === "error") goIdle(); }, 2500);
    return;
  }
  chunks = [];
  autoRecording = auto && !!audioCtx;
  followUpMode = followUp;
  lastSpoke = false;
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
  mediaRecorder.onstop = handleRecordingStop;
  mediaRecorder.start();
  setState("listening",
    followUp ? 'Listening... (say "that\'s all" to stop)'
             : auto ? "Listening..." : "Listening... tap the orb again when done");
  if (autoRecording) watchSilence(waitMs);
}

function stopRecording() {
  clearInterval(silenceTimer);
  liveMicLevel = 0;
  if (mediaRecorder && mediaRecorder.state === "recording") mediaRecorder.stop();
}

async function handleRecordingStop() {
  clearInterval(silenceTimer);
  liveMicLevel = 0;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  const wasAuto = autoRecording, wasFollowUp = followUpMode;
  autoRecording = false;
  followUpMode = false;
  const mime = (mediaRecorder && mediaRecorder.mimeType) || "audio/webm";
  const blob = new Blob(chunks, { type: mime });

  if (discardNext) {
    discardNext = false;
    endConversation();
    goIdle();
    return;
  }
  if (wasAuto && !lastSpoke) {
    endConversation();
    goIdle(wasFollowUp ? undefined : "I didn't hear anything.");
    return;
  }
  if (blob.size < 2000) {
    endConversation();
    goIdle("Didn't catch that.");
    return;
  }

  working = true;
  try {
    setState("thinking", "Transcribing...");
    const ext = mime.includes("mp4") ? "mp4" : mime.includes("ogg") ? "ogg" : "webm";
    const form = new FormData();
    form.append("audio", blob, `speech.${ext}`);

    const res = await fetch("/stt", { method: "POST", body: form });
    if (!res.ok) throw new Error(`Transcription failed (${res.status})`);
    const { text, uncertain } = await res.json();

    if (!text) {
      endConversation();
      goIdle("I heard nothing.");
      return;
    }
    voiceTurn = true;
    await ask(text, !!uncertain);
  } catch (err) {
    addMessage("Sorry, something went wrong: " + err.message, "jarvis");
    endConversation();
    recordClientDiag("stt", "error", `Voice/STT error: ${err.message || "failed"}`);
    setState("error", "Voice error: " + err.message);
    setTimeout(() => { if (currentState === "error") goIdle(); }, 2500);
  } finally {
    working = false;
  }
}

function handleMicToggle() {
  if (working) return;
  if (mediaRecorder && mediaRecorder.state === "recording") {
    if (followUpMode) discardNext = true;
    stopRecording();
  } else {
    startRecording(false);
  }
}

orb.addEventListener("click", handleMicToggle);
if (micBtn) micBtn.addEventListener("click", handleMicToggle);

// ---------- Typing & Action Controls ----------
async function sendTyped() {
  const text = input.value.trim();
  if (!text || working) return;
  input.value = "";
  working = true;
  voiceTurn = false;
  try { await ask(text); } finally { working = false; }
}
sendBtn.addEventListener("click", sendTyped);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (prefs.enterToSend || e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    sendTyped();
  }
});

if (clearChatBtn) clearChatBtn.addEventListener("click", async () => {
  if (working) return;
  const conv = getActiveConv();
  if (conv) {
    conv.messages = [];
    conv.title = "New Chat";
    conv.updatedAt = Date.now();
    saveConvStore();
  }
  viewingArchive = false;
  renderActiveConversation();
  renderConvList();
  await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: "clear history", uncertain: false }),
  }).catch(() => {});
});

if (newChatBtn) newChatBtn.addEventListener("click", startNewChat);
if (convSearch) convSearch.addEventListener("input", renderConvList);

if (startFreshBtn) startFreshBtn.addEventListener("click", async () => {
  clearChatBtn.click();
  switchView("home");
});

if (clearBackendMemBtn) clearBackendMemBtn.addEventListener("click", async () => {
  if (!window.confirm("Clear Jarvis's temporary backend conversation context?")) return;
  await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: "clear history", uncertain: false }),
  }).catch(() => {});
  addMessage("Backend conversation context cleared.", "jarvis");
  switchView("home");
});

if (clearScreenCtxBtn) clearScreenCtxBtn.addEventListener("click", async () => {
  if (!window.confirm("Clear Jarvis's temporary Screen Awareness context?")) return;
  await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: "clear screen context", uncertain: false }),
  }).catch(() => {});
  addMessage("Screen context cleared.", "jarvis");
  switchView("home");
});

function bindTogglePref(el, key, label) {
  if (!el) return;
  el.addEventListener("change", () => {
    prefs[key] = el.checked;
    savePrefs();
    applyPrefs();
    showSettingsFeedback(`${label} ${el.checked ? "enabled" : "disabled"}.`);
  });
}

function bindSelectPref(el, key, label) {
  if (!el) return;
  el.addEventListener("change", () => {
    prefs[key] = el.value;
    savePrefs();
    applyPrefs();
    showSettingsFeedback(`${label} updated.`);
  });
}

bindSelectPref(prefTheme, "theme", "Theme");
bindSelectPref(prefAccent, "accent", "Accent color");
bindSelectPref(prefOrbIntensity, "orbIntensity", "Orb intensity");
bindSelectPref(prefFontScale, "fontScale", "Font scale");
bindSelectPref(prefVoiceMode, "voiceMode", "TTS playback mode");
bindSelectPref(prefBrowserVoice, "browserVoice", "Browser voice");
bindSelectPref(prefLanguage, "language", "Language preference");

bindTogglePref(prefWaveform, "waveform", "Waveform visualization");
bindTogglePref(prefReducedMotion, "reducedMotion", "Reduced motion");
bindTogglePref(prefHighContrast, "highContrast", "High contrast");
bindTogglePref(prefTimestamps, "timestamps", "Message timestamps");
bindTogglePref(prefCompactChat, "compactChat", "Compact chat");
bindTogglePref(prefBeep, "beep", "Wake chime");
bindTogglePref(prefFollowUp, "autoFollowUp", "Auto follow-up listening");
bindTogglePref(prefEnterToSend, "enterToSend", "Enter-to-send");
bindTogglePref(prefShortcuts, "shortcutsEnabled", "Keyboard shortcuts");

if (prefSpeechRate) prefSpeechRate.addEventListener("input", () => {
  const val = parseFloat(prefSpeechRate.value);
  if (!Number.isNaN(val)) {
    prefs.speechRate = val;
    applyPrefs();
    savePrefs();
    showSettingsFeedback(`Speech rate set to ${val.toFixed(2).replace(/0$/, "")}x.`);
  }
});

if (prefSpeechVolume) prefSpeechVolume.addEventListener("input", () => {
  const val = parseFloat(prefSpeechVolume.value);
  if (!Number.isNaN(val)) {
    prefs.speechVolume = val;
    applyPrefs();
    savePrefs();
    showSettingsFeedback(`Speech volume set to ${Math.round(val * 100)}%.`);
  }
});

if (previewVoiceBtn) previewVoiceBtn.addEventListener("click", () => {
  speak("Hello, I am Jarvis. Voice settings are active.");
});

if (exportPrefsBtn) exportPrefsBtn.addEventListener("click", () => {
  const payload = {
    schemaVersion: 3,
    exportedAt: new Date().toISOString(),
    preferences: { ...prefs },
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "jarvis-ui-preferences.json";
  a.click();
  URL.revokeObjectURL(url);
  showSettingsFeedback("Preferences exported as JSON.");
});

if (importPrefsBtn && importPrefsFile) {
  importPrefsBtn.addEventListener("click", () => importPrefsFile.click());
  importPrefsFile.addEventListener("change", async () => {
    const file = importPrefsFile.files && importPrefsFile.files[0];
    importPrefsFile.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (!parsed || typeof parsed !== "object" || parsed.schemaVersion !== 3 || !parsed.preferences) {
        showSettingsFeedback("Invalid config: expected schemaVersion 3 preferences object.");
        return;
      }
      const check = validatePrefsObject(parsed.preferences, true);
      if (!check.ok) {
        showSettingsFeedback(`Import rejected: ${check.error}`);
        return;
      }
      if (!window.confirm("Replace your current UI preferences with the imported configuration?")) return;
      Object.assign(prefs, DEFAULT_PREFS, check.values);
      savePrefs();
      applyPrefs();
      showSettingsFeedback("Preferences imported successfully.");
    } catch {
      showSettingsFeedback("Import rejected: malformed JSON file.");
    }
  });
}

if (resetPrefsBtn) resetPrefsBtn.addEventListener("click", () => {
  if (!window.confirm("Reset all UI preferences to defaults?")) return;
  Object.assign(prefs, DEFAULT_PREFS);
  savePrefs();
  applyPrefs();
  showSettingsFeedback("Preferences reset to defaults.");
});

// ---------- Honest Backend / Voice Readiness Polling ----------
let healthInFlight = false;
const clientDiagEvents = [];

function recordClientDiag(component, level, message) {
  const ts = new Date().toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  clientDiagEvents.unshift({ ts, component, level, message: String(message || "").slice(0, 140) });
  if (clientDiagEvents.length > 20) clientDiagEvents.length = 20;
}

function setBadge(el, state, label) {
  if (!el) return;
  const cls = ["healthy", "degraded", "unavailable", "unknown"].includes(state) ? state : "unknown";
  el.className = `status-tag ${cls}`;
  el.textContent = label;
}

function formatUptime(secs) {
  if (typeof secs !== "number" || secs < 0) return "Unavailable";
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const s = secs % 60;
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

async function getBrowserMicStatus() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return "Unavailable";
  if (navigator.permissions && navigator.permissions.query) {
    try {
      const p = await navigator.permissions.query({ name: "microphone" });
      if (p.state === "granted") return "Granted";
      if (p.state === "denied") return "Denied";
      return "Prompt (Not yet granted)";
    } catch { /* fall through */ }
  }
  return "Unknown";
}

function getPlaybackStatus() {
  if (currentAudio && !currentAudio.paused) return "Playing (Edge TTS)";
  if ("speechSynthesis" in window && speechSynthesis.speaking) return "Playing (Browser)";
  return "speechSynthesis" in window ? "Idle (Browser fallback ready)" : "Idle";
}

function renderDiagnostics(serverEvents) {
  if (!diagLogList) return;
  const combined = [...clientDiagEvents, ...(Array.isArray(serverEvents) ? serverEvents : [])].slice(0, 30);
  diagLogList.innerHTML = "";
  if (!combined.length) {
    const empty = document.createElement("div");
    empty.className = "diag-empty";
    empty.textContent = "No diagnostic events recorded.";
    diagLogList.appendChild(empty);
    return;
  }
  for (const ev of combined) {
    const row = document.createElement("div");
    row.className = `diag-item ${ev.level || "info"}`;
    const ts = document.createElement("span");
    ts.className = "diag-ts";
    ts.textContent = ev.ts || "--:--:--";
    const comp = document.createElement("span");
    comp.className = "diag-comp";
    comp.textContent = ev.component || "sys";
    const msg = document.createElement("span");
    msg.className = "diag-msg";
    msg.textContent = ev.message || "";
    row.append(ts, comp, msg);
    diagLogList.appendChild(row);
  }
}

function updateConnUI(online) {
  backendOnline = online;
  connPill.className = `conn-pill ${online ? "online" : "offline"}`;
  connText.textContent = online ? "FastAPI Online" : "Offline";
  if (statBackend) statBackend.textContent = online ? "Online" : "Offline";
  if (statFrontend) statFrontend.textContent = online ? "Connected" : "Disconnected";
}

async function refreshHealthStatus() {
  if (healthInFlight) return;
  healthInFlight = true;
  if (refreshStatusBtn) refreshStatusBtn.disabled = true;
  try {
    const micStatus = await getBrowserMicStatus();
    if (statMic) statMic.textContent = micStatus;
    if (statPlayback) statPlayback.textContent = getPlaybackStatus();

    const res = await fetch("/system/status");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    updateConnUI(true);
    if (currentState === "offline") goIdle();

    // Core
    const uptime = data.core && typeof data.core.uptime_seconds === "number" ? formatUptime(data.core.uptime_seconds) : "Unavailable";
    if (statUptime) statUptime.textContent = uptime;
    setBadge(badgeCore, "healthy", "Healthy");

    // AI Providers
    const ai = data.ai || {};
    const groq = ai.groq || {};
    const qwen = ai.qwen || {};
    if (statActiveAI) statActiveAI.textContent = ai.active_provider || "Unavailable";
    if (statFallback) statFallback.textContent = ai.fallback_status || "Unavailable";
    if (prefAIPrimary) prefAIPrimary.textContent = groq.configured ? (groq.available ? "Groq Cloud (Available)" : `Groq Cloud (Cooldown ${groq.cooldown_seconds || 0}s)`) : "Groq Not Configured";
    if (prefAIFallback) prefAIFallback.textContent = ai.fallback_status || "Unavailable";
    if (prefAIModel) prefAIModel.textContent = ai.active_provider || "Unavailable";
    if (statGroq) {
      if (!groq.configured) statGroq.textContent = "Not configured";
      else if (groq.available) statGroq.textContent = `Available (${groq.model || "Groq"})`;
      else statGroq.textContent = `Cooldown (${groq.cooldown_seconds || 0}s${groq.last_error ? `, ${groq.last_error}` : ""})`;
    }
    if (statQwen) {
      if (qwen.loaded) statQwen.textContent = `Loaded (${qwen.model || "Qwen"})`;
      else if (qwen.retry_cooldown_seconds > 0) statQwen.textContent = `Load failed (retry ${qwen.retry_cooldown_seconds}s)`;
      else statQwen.textContent = `Lazy / Standby (${qwen.model || "Qwen"})`;
    }
    if (groq.available) {
      setBadge(badgeAI, "healthy", "Healthy");
      if (groqHintPill) groqHintPill.textContent = "LLM: Groq Active";
      if (teleAI) teleAI.textContent = "Groq";
    } else if (qwen.loaded || qwen.retry_cooldown_seconds === 0) {
      setBadge(badgeAI, "degraded", "Degraded (Fallback)");
      if (groqHintPill) groqHintPill.textContent = "LLM: Local Fallback";
      if (teleAI) teleAI.textContent = "Qwen";
    } else {
      setBadge(badgeAI, "unavailable", "Unavailable");
      if (groqHintPill) groqHintPill.textContent = "LLM: Unavailable";
      if (teleAI) teleAI.textContent = "Unavailable";
    }
    if (coreHudTag) coreHudTag.textContent = "NEURAL CORE // ONLINE";

    // Voice Services
    const voice = data.voice || {};
    const w = voice.wake || {};
    const stt = voice.stt || {};
    const tts = voice.tts || {};
    const wakeLabel = w.running ? (w.paused ? "Wake: Ready" : "Wake: Active") : "Wake: Off";
    if (voiceReadyPill) voiceReadyPill.textContent = wakeLabel;
    if (teleVoice) teleVoice.textContent = w.running ? (w.paused ? "Ready" : "Active") : "Manual";
    if (statWake) statWake.textContent = w.running ? (w.paused ? "Ready (Paused)" : "Listening") : (w.error || "Stopped / Disabled");
    if (statSTT) statSTT.textContent = stt.engine ? `${stt.engine} (${stt.model}, ${stt.loaded ? "loaded" : "lazy"})` : "Unavailable";
    if (statTTS) statTTS.textContent = tts.engine ? `${tts.engine} (${tts.voice || "default"})` : "Unavailable";
    if (micStatus === "Denied") setBadge(badgeVoice, "degraded", "Mic Denied");
    else if (w.running || stt.engine) setBadge(badgeVoice, w.running ? "healthy" : "degraded", w.running ? "Healthy" : "Wake Off");
    else setBadge(badgeVoice, "unknown", "Unknown");

    // Screen Awareness
    const scr = data.screen || {};
    setScreenActive(!!scr.active);
    if (statScreenPerm) statScreenPerm.textContent = scr.permission_model === "explicit_single_use_token" ? "Single-use token (Enforced)" : "Unavailable";
    if (statScreenOCR) statScreenOCR.textContent = scr.ocr_engine ? `${scr.ocr_engine} (${scr.ocr_loaded ? "loaded" : "lazy"})` : "Unavailable";
    if (statScreenCV) statScreenCV.textContent = scr.opencv_available ? "Available (In-memory)" : "Unavailable";
    if (statScreenVLM) {
      if (scr.florence_error) statScreenVLM.textContent = `Error (${scr.florence_error})`;
      else statScreenVLM.textContent = `${scr.florence_mode || "auto"} (${scr.florence_loaded ? "loaded" : "lazy"})`;
    }
    setBadge(badgeScreen, scr.opencv_available && scr.ocr_engine ? "healthy" : "degraded", scr.active ? "Active" : "Healthy");

    // Desktop Automation (MCP)
    const mcp = data.mcp || {};
    if (statMCP) statMCP.textContent = mcp.connected ? "Connected" : "Disconnected";
    if (statMCPServer) statMCPServer.textContent = mcp.server || "Unavailable";
    if (statMCPTools) statMCPTools.textContent = mcp.connected ? `${mcp.tool_count} tools (${(mcp.tools || []).slice(0, 4).join(", ")}${mcp.tool_count > 4 ? "..." : ""})` : "Unavailable";
    setBadge(badgeMCP, mcp.connected ? "healthy" : "unavailable", mcp.connected ? "Healthy" : "Unavailable");

    // Resources
    const r = data.resources || {};
    if (r.available) {
      if (statCPU) statCPU.textContent = r.cpu_percent !== null ? `${r.cpu_percent}%` : "Unavailable";
      if (statRAM) statRAM.textContent = r.ram_percent !== null ? `${r.ram_used_gb} / ${r.ram_total_gb} GB (${r.ram_percent}%)` : "Unavailable";
      if (statAvailRAM) statAvailRAM.textContent = r.ram_available_gb !== null ? `${r.ram_available_gb} GB` : "Unavailable";
      if (statProcRAM) statProcRAM.textContent = r.process_rss_mb !== null ? `${r.process_rss_mb} MB` : "Unavailable";
      setBadge(badgeResources, (r.ram_percent || 0) > 88 ? "degraded" : "healthy", (r.ram_percent || 0) > 88 ? "High RAM" : "Healthy");
    } else {
      if (statCPU) statCPU.textContent = "Unavailable";
      if (statRAM) statRAM.textContent = "Unavailable";
      if (statAvailRAM) statAvailRAM.textContent = "Unavailable";
      if (statProcRAM) statProcRAM.textContent = "Unavailable";
      setBadge(badgeResources, "unavailable", "Unavailable");
    }

    // Overall badge
    const degraded = !groq.available || !mcp.connected || !w.running || micStatus === "Denied";
    setBadge(statOverallBadge, degraded ? "degraded" : "healthy", degraded ? "Degraded" : "Healthy");
    if (statLastRefresh) statLastRefresh.textContent = new Date().toLocaleTimeString([], { hour12: false });
    renderDiagnostics(data.diagnostics);
  } catch (err) {
    if (backendOnline) recordClientDiag("backend", "error", `Health check failed: ${err.message || "unreachable"}`);
    updateConnUI(false);
    if (voiceReadyPill) voiceReadyPill.textContent = "Voice: Offline";
    if (groqHintPill) groqHintPill.textContent = "LLM: Offline";
    if (teleAI) teleAI.textContent = "Offline";
    if (teleVoice) teleVoice.textContent = "Offline";
    if (coreHudTag) coreHudTag.textContent = "NEURAL CORE // OFFLINE";
    setBadge(badgeCore, "unavailable", "Offline");
    setBadge(badgeAI, "unknown", "Unknown");
    setBadge(badgeVoice, "unknown", "Unknown");
    setBadge(badgeScreen, "unknown", "Unknown");
    setBadge(badgeMCP, "unknown", "Unknown");
    setBadge(badgeResources, "unknown", "Unknown");
    setBadge(statOverallBadge, "unavailable", "Unavailable");
    if (statLastRefresh) statLastRefresh.textContent = new Date().toLocaleTimeString([], { hour12: false });
    renderDiagnostics([]);
    if (!working) setState("offline", "Backend unreachable. Retrying connection...");
  } finally {
    healthInFlight = false;
    if (refreshStatusBtn) refreshStatusBtn.disabled = false;
  }
}

if (refreshStatusBtn) refreshStatusBtn.addEventListener("click", refreshHealthStatus);

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && !working) refreshHealthStatus();
});

document.addEventListener("keydown", (e) => {
  if (!prefs.shortcutsEnabled) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    switchView("home");
    if (input) input.focus();
    return;
  }
  if (e.key === "Escape") {
    closeMobileNav(true);
    if (currentState === "speaking") {
      stopSpeaking();
      endConversation();
      goIdle("Speech stopped.");
    }
  }
});

// Initialize
loadConvStore();
renderActiveConversation();
renderConvList();
updateWaveformLoop();
refreshHealthStatus();
setInterval(() => { if (!document.hidden && !working) refreshHealthStatus(); }, 8000);
