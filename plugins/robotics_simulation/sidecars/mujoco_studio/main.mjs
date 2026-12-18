// Copyright 2026 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * @fileoverview MuJoCo Studio Web Sidecar Proxy.
 *
 * Bridges the Sidecar AuxPane iframe to the agent-controlled Python
 * `studiod` (`WebViewer` + Studio `hot_reload`):
 *   - Serves `/preload.js` and `/_sidecar/info` via `SidecarApp`.
 *   - Serves `standby.html` when no simulation daemon is active and auto-switches
 *     via SSE (`/_studio/events`) as soon as `studiod` starts.
 *   - Reverse-proxies HTTP (`/` HTML with injected token-forwarding shim and
 *     lazy `0x0` hidden-pane visibility gate, `/web_client.js`,
 *     `/web_client.wasm`, `/model`, `/model?total_bytes`, `/assets/*`) and
 *     strips COOP/COEP on the proxied AuxPane response for clean iframe
 *     embedding while leaving `web_server.py` untouched for standalone tabs.
 *   - Defers `web_client.js` WASM/WebGL2 boot in `0x0` pre-warmed hidden AuxPane
 *     tabs and reloads on collapse so hidden tabs never hold the single `/ui`
 *     controller lock.
 *   - Tunnels binary WebSocket upgrades (`/state`, `/ui`, `/drop`) at 60Hz over
 *     loopback TCP with `TCP_NODELAY` (and provides an HTTP-tunneled WebSocket
 *     transport over `/_studio/ws/*` when embedded under custom schemes like
 *     Antigravity's `plugin://` inside an `https://` workbench where Chromium
 *     blocks `ws://` Mixed Content), replacing a page's stale tunnel when it
 *     reconnects with the same `?sid=` so a reloaded pane reclaims control.
 *   - Exposes `/_studio/status`, `/_studio/sessions`, `/_studio/context`,
 *     `/_studio/context/capture`, `/_studio/reload`, and `/_studio/notify`.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const STANDBY_HTML_PATH = path.join(__dirname, 'standby.html');
const DEFAULT_MAX_SESSIONS = 6;
const MAX_JSON_BODY_BYTES = 1 * 1024 * 1024;
const MAX_WS_POLL_BODY_BYTES = 64 * 1024;
const MAX_WS_SEND_BODY_BYTES = 1 * 1024 * 1024;
const MAX_WS_DROP_BODY_BYTES = 64 * 1024 * 1024 + 1024;
const MAX_HTML_PROXY_BYTES = 16 * 1024 * 1024;
const MAX_CONTROL_RESPONSE_BYTES = 64 * 1024;
const MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024;
// RFC 6455 section 4.1 / RFC 9110 HTTP token characters.
const WS_PROTOCOL_TOKEN_RE = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;

class PayloadTooLargeError extends Error {
  /**
   * @param {number} maxBytes
   */
  constructor(maxBytes) {
    super(`Request body exceeds ${maxBytes} bytes`);
    this.code = 'PAYLOAD_TOO_LARGE';
    this.statusCode = 413;
  }
}

function resolvePositiveByteLimit(raw, fallback) {
  if (raw === undefined || raw === null) return fallback;
  const n = Number(raw);
  return Number.isInteger(n) && n > 0 ? n : fallback;
}

/**
 * Resolves the maximum number of concurrent per-conversation Studio sessions
 * before LRU eviction of inactive daemons (`0` disables the cap).
 * @param {!Object=} options
 * @return {number}
 */
function resolveMaxSessions(options = {}) {
  if (
    options &&
    options.maxSessions !== undefined &&
    options.maxSessions !== null
  ) {
    const n = Number(options.maxSessions);
    return Number.isInteger(n) && n >= 0 ? n : DEFAULT_MAX_SESSIONS;
  }
  const envRaw = String(process.env.MUJOCO_STUDIO_MAX_SESSIONS || '').trim();
  if (!envRaw) return DEFAULT_MAX_SESSIONS;
  const parsed = Number(envRaw);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : DEFAULT_MAX_SESSIONS;
}

// Strip sidecar gateway auth and session routing query params before forwarding
// to web_server.py so valueless query strings like `/model?total_bytes` match
// `query_string == "total_bytes"`.
const STRIPPED_QUERY_PARAMS = new Set([
  'token',
  '_sidecar_token',
  'conversationId',
  'session',
]);

// Strip cross-origin isolation headers on the AuxPane proxy hop so non-isolated
// host iframes embed cleanly without modifying web_server.py itself.
const STRIPPED_RESPONSE_HEADERS = new Set([
  'cross-origin-opener-policy',
  'cross-origin-embedder-policy',
  'content-length',
]);

function sanitizeUidTag(raw) {
  const cleaned = String(raw || '')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_.-]/g, '_');
  return cleaned || 'default';
}

const WINDOWS_RESERVED_STEMS = new Set([
  'con',
  'prn',
  'aux',
  'nul',
  'com1',
  'com2',
  'com3',
  'com4',
  'com5',
  'com6',
  'com7',
  'com8',
  'com9',
  'lpt1',
  'lpt2',
  'lpt3',
  'lpt4',
  'lpt5',
  'lpt6',
  'lpt7',
  'lpt8',
  'lpt9',
]);

/**
 * Sanitizes a conversation/session ID for safe use as a map key and filename.
 * Maps empty or `'default'` values to `''` (the legacy default session slot).
 * @param {string=} raw
 * @return {string}
 */
export function sanitizeSessionId(raw) {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return '';
  let cleaned = trimmed
    .replace(/[^a-zA-Z0-9_.-]/g, '_')
    .replace(/^\.+/, '')
    .slice(0, 128);
  if (!cleaned || cleaned.toLowerCase() === 'default') return '';
  const stem = cleaned.split('.')[0].toLowerCase();
  if (WINDOWS_RESERVED_STEMS.has(stem)) {
    cleaned = `s_${cleaned}`.slice(0, 128);
  }
  return cleaned;
}

/**
 * Parses a valid TCP port number (`1..65535`), returning `0` otherwise.
 * @param {*} raw
 * @return {number}
 */
function parseValidPort(raw) {
  const n = Number(raw);
  return Number.isInteger(n) && n >= 1 && n <= 65535 ? n : 0;
}

/**
 * Returns `raw` if it is a safe header-compatible control token string, or `''`.
 * @param {*} raw
 * @return {string}
 */
function sanitizeControlToken(raw) {
  if (typeof raw !== 'string') return '';
  if (raw.length === 0 || raw.length > 256) return '';
  if (/[\r\n\0]/.test(raw)) return '';
  return raw;
}

/**
 * Returns true if `pid` appears to be a live process owned by the current user.
 * @param {number} pid
 * @return {boolean}
 */
export function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (_) {
    return false;
  }
}

/**
 * Detects whether this Node process runs inside an isolated Linux PID
 * namespace (e.g. a sandboxed sidecar where host `studiod.py` PIDs are not
 * visible to `process.kill(pid, 0)`).
 * @return {boolean}
 */
function isInIsolatedPidNamespace() {
  if (process.platform !== 'linux') return false;
  if (process.pid === 1) return true;
  if (typeof process.getuid !== 'function') return false;
  const uid = process.getuid();
  if (uid <= 0) return false;
  try {
    return fs.statSync('/proc/1').uid === uid;
  } catch (_) {
    return false;
  }
}

/**
 * Validates via `lstat` that `targetPath` is not a symlink, matches
 * `expectDir`, and (on POSIX) is owned by the current user and not
 * group/world-writable.
 * @param {string} targetPath
 * @param {boolean} expectDir
 * @return {boolean}
 */
function isSafeOwnedPath(targetPath, expectDir) {
  try {
    const st = fs.lstatSync(targetPath);
    if (st.isSymbolicLink()) return false;
    if (expectDir ? !st.isDirectory() : !st.isFile()) return false;
    if (typeof process.getuid === 'function') {
      if (st.uid !== process.getuid()) return false;
      if ((st.mode & 0o022) !== 0) return false;
    }
    return true;
  } catch (_) {
    return false;
  }
}

function safeOsUsername() {
  try {
    return (os.userInfo && os.userInfo().username) || '';
  } catch (_) {
    return '';
  }
}

/**
 * Returns the UID tag used for shared temp discovery files.
 * @return {string}
 */
export function getUidTag() {
  if (typeof process.getuid === 'function') {
    return String(process.getuid());
  }
  const raw =
    process.env.USERNAME ||
    process.env.USER ||
    safeOsUsername() ||
    'default';
  return sanitizeUidTag(raw);
}

/**
 * Returns candidate UID tags to check on platforms without `process.getuid()`.
 * @return {!Array<string>}
 */
export function getCandidateUidTags() {
  const primary = getUidTag();
  if (typeof process.getuid === 'function') {
    return [primary];
  }
  const tags = [primary];
  for (const raw of [
    process.env.USERNAME || '',
    process.env.USER || '',
    safeOsUsername(),
    'default',
  ]) {
    if (!raw) continue;
    for (const candidate of [sanitizeUidTag(raw), String(raw).trim()]) {
      if (candidate && !tags.includes(candidate)) {
        tags.push(candidate);
      }
    }
  }
  return tags;
}

/**
 * Appends `<tmp>/<filename>` and, on POSIX when `osTmpDir` is not `/tmp` (such
 * as `/var/folders/.../T` on macOS), also `/tmp/<filename>` so tools using
 * either `$TMPDIR` or `/tmp` converge on the same discovery files.
 * @param {!Array<string>} paths
 * @param {string} osTmpDir
 * @param {string} filename
 */
export function appendSharedTmpPaths(paths, osTmpDir, filename) {
  const first = path.join(osTmpDir, filename);
  if (!paths.includes(first)) {
    paths.push(first);
  }
  if (process.platform === 'win32') {
    return;
  }
  try {
    if (fs.realpathSync(osTmpDir) !== fs.realpathSync('/tmp')) {
      const slashPath = path.join('/tmp', filename);
      if (!paths.includes(slashPath)) {
        paths.push(slashPath);
      }
    }
  } catch (_) {
    if (path.resolve(osTmpDir) !== '/tmp') {
      const slashPath = path.join('/tmp', filename);
      if (!paths.includes(slashPath)) {
        paths.push(slashPath);
      }
    }
  }
}

/**
 * Candidate paths where `studiod.py` writes `session.json`.
 * @return {!Array<string>}
 */
export function getCandidateSessionPaths() {
  const paths = [];
  if (process.env.MUJOCO_STUDIO_SESSION_FILE) {
    paths.push(process.env.MUJOCO_STUDIO_SESSION_FILE);
    return paths;
  }
  if (process.env.PLUGIN_DATA) {
    paths.push(path.join(process.env.PLUGIN_DATA, 'session.json'));
  }
  if (process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR) {
    paths.push(
      path.join(process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR, 'session.json'),
    );
  }
  const tmpDir = os.tmpdir();
  for (const tag of getCandidateUidTags()) {
    appendSharedTmpPaths(paths, tmpDir, `mujoco_studio_session_${tag}.json`);
  }
  return paths;
}

/**
 * Candidate directories where per-conversation `studiod.py` daemons write
 * `<session_id>.json` files.
 * @param {!Object=} options
 * @return {!Array<string>}
 */
export function getCandidateSessionDirs(options = {}) {
  if (options && options.sessionDirs !== undefined) {
    return Array.isArray(options.sessionDirs) ? options.sessionDirs : [];
  }
  // When a caller/test explicitly isolates legacy sessionPaths or
  // MUJOCO_STUDIO_SESSION_FILE without setting sessionDirs/SESSIONS_DIR,
  // avoid scanning real per-user host session directories.
  if (options && options.sessionPaths !== undefined) {
    return [];
  }
  if (process.env.MUJOCO_STUDIO_SESSIONS_DIR) {
    return [process.env.MUJOCO_STUDIO_SESSIONS_DIR];
  }
  if (process.env.MUJOCO_STUDIO_SESSION_FILE) {
    return [];
  }
  const dirs = [];
  if (process.env.PLUGIN_DATA) {
    dirs.push(path.join(process.env.PLUGIN_DATA, 'sessions'));
  }
  if (process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR) {
    dirs.push(path.join(process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR, 'sessions'));
  }
  const tmpDir = os.tmpdir();
  for (const tag of getCandidateUidTags()) {
    appendSharedTmpPaths(dirs, tmpDir, `mujoco_studio_sessions_${tag}`);
  }
  return dirs;
}

/**
 * Candidate paths where `main.mjs` publishes its sidecar info for `studiod.py`.
 * @param {!Object=} options
 * @return {!Array<string>}
 */
export function getSidecarInfoPaths(options = {}) {
  if (options && options.sidecarInfoPath) {
    return [options.sidecarInfoPath];
  }
  if (process.env.MUJOCO_STUDIO_SIDECAR_FILE) {
    return [process.env.MUJOCO_STUDIO_SIDECAR_FILE];
  }
  const paths = [];
  if (process.env.PLUGIN_DATA) {
    paths.push(path.join(process.env.PLUGIN_DATA, 'sidecar.json'));
  }
  if (process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR) {
    paths.push(
      path.join(process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR, 'sidecar.json'),
    );
  }
  const tmpDir = os.tmpdir();
  for (const tag of getCandidateUidTags()) {
    appendSharedTmpPaths(paths, tmpDir, `mujoco_studio_sidecar_${tag}.json`);
  }
  return paths;
}

/**
 * Candidate runtime directory roots where `studiod.py` writes
 * `latest_snapshot.json` (mirrors `studiod/state.py:default_runtime_dir`).
 * @param {!Object=} options
 * @return {!Array<string>}
 */
export function getExpectedRuntimeRoots(options = {}) {
  if (options && options.allowedRuntimeDirs !== undefined) {
    return Array.isArray(options.allowedRuntimeDirs)
      ? options.allowedRuntimeDirs.filter(
          (d) => typeof d === 'string' && d.length > 0,
        )
      : [];
  }
  const roots = [];
  if (process.env.MUJOCO_STUDIO_RUNTIME_DIR) {
    roots.push(process.env.MUJOCO_STUDIO_RUNTIME_DIR);
  }
  if (process.env.PLUGIN_DATA) {
    roots.push(path.join(process.env.PLUGIN_DATA, 'workspaces'));
  }
  if (process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR) {
    roots.push(
      path.join(process.env.ANTIGRAVITY_EXECUTABLE_DATA_DIR, 'workspaces'),
    );
  }
  const tmpDir = os.tmpdir();
  for (const tag of getCandidateUidTags()) {
    appendSharedTmpPaths(roots, tmpDir, `mujoco_studio_${tag}`);
  }
  return roots;
}

function isPathWithinRoot(candidatePath, rootPath) {
  let normCandidate = path.resolve(candidatePath);
  let normRoot = path.resolve(rootPath);
  if (process.platform === 'win32') {
    normCandidate = normCandidate.toLowerCase();
    normRoot = normRoot.toLowerCase();
  }
  const rel = path.relative(normRoot, normCandidate);
  return (
    rel !== '' &&
    rel !== '..' &&
    !rel.startsWith(`..${path.sep}`) &&
    !path.isAbsolute(rel)
  );
}

/**
 * Reads a `latest_snapshot.json` fallback file only if it is an owned,
 * non-symlink regular file strictly contained inside one of `allowedRoots`.
 * @param {*} snapPath
 * @param {!Array<string>} allowedRoots
 * @param {number=} maxBytes
 * @return {?Object}
 */
function readSafeSnapshotJson(
  snapPath,
  allowedRoots,
  maxBytes = MAX_SNAPSHOT_BYTES,
) {
  if (
    typeof snapPath !== 'string' ||
    snapPath.length === 0 ||
    snapPath.includes('\0')
  ) {
    return null;
  }
  if (!path.isAbsolute(snapPath)) return null;
  if (path.basename(snapPath) !== 'latest_snapshot.json') return null;
  if (!isSafeOwnedPath(snapPath, false)) return null;
  let realSnap;
  try {
    realSnap = fs.realpathSync(snapPath);
  } catch (_) {
    return null;
  }
  if (path.basename(realSnap) !== 'latest_snapshot.json') return null;
  if (!isSafeOwnedPath(path.dirname(realSnap), true)) return null;
  let contained = false;
  for (const root of allowedRoots) {
    try {
      const realRoot = fs.realpathSync(root);
      if (isPathWithinRoot(realSnap, realRoot)) {
        contained = true;
        break;
      }
    } catch (_) {}
  }
  if (!contained) return null;
  const openFlags = fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0);
  let fd = -1;
  try {
    fd = fs.openSync(realSnap, openFlags);
    const st = fs.fstatSync(fd);
    if (!st.isFile() || st.size > maxBytes) return null;
    if (typeof process.getuid === 'function') {
      if (st.uid !== process.getuid()) return null;
      if ((st.mode & 0o022) !== 0) return null;
    }
    const raw = fs.readFileSync(fd, 'utf-8');
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? parsed
      : null;
  } catch (_) {
    return null;
  } finally {
    if (fd >= 0) {
      try {
        fs.closeSync(fd);
      } catch (_) {}
    }
  }
}

/**
 * Clears the WASM shared-memory limits flag (`0x02`) in Section 2 (`Import`)
 * and Section 5 (`Memory`) when running in a non-`crossOriginIsolated` AuxPane
 * iframe where `SharedArrayBuffer` is unavailable. Pre-released `mujoco` wheels
 * compile `web_client.wasm` with `-pthread` (`flags = 0x03`), while `web_client`
 * itself runs single-threaded on the main thread; W3C WASM Threads permits all
 * `0xFE` atomic instructions on unshared (`0x01`) linear memory. Returns
 * `input` untouched with zero copy when no shared memory descriptor is present.
 * @param {!BufferSource} input
 * @return {!BufferSource}
 */
export function stripWasmSharedMemoryFlag(input) {
  const src =
    input instanceof Uint8Array
      ? input
      : ArrayBuffer.isView(input)
        ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
        : input instanceof ArrayBuffer
          ? new Uint8Array(input)
          : null;
  if (!src || src.length < 8) return input;
  if (
    src[0] !== 0x00 ||
    src[1] !== 0x61 ||
    src[2] !== 0x73 ||
    src[3] !== 0x6d ||
    src[4] !== 0x01 ||
    src[5] !== 0x00 ||
    src[6] !== 0x00 ||
    src[7] !== 0x00
  ) {
    return input;
  }

  let pos = 8;
  function readU32() {
    let result = 0;
    let shift = 0;
    while (pos < src.length) {
      const byte = src[pos++];
      result |= (byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) break;
      shift += 7;
    }
    return result >>> 0;
  }
  function skipLeb() {
    while (pos < src.length && (src[pos++] & 0x80) !== 0) {}
  }

  const patchOffsets = [];
  while (pos < src.length) {
    const sectionId = src[pos++];
    const sectionLen = readU32();
    const sectionEnd = pos + sectionLen;
    if (sectionEnd > src.length || sectionId > 5) break;

    if (sectionId === 2) {
      const count = readU32();
      for (let i = 0; i < count && pos < sectionEnd; i++) {
        const modLen = readU32();
        pos += modLen;
        const fieldLen = readU32();
        pos += fieldLen;
        if (pos >= sectionEnd) break;
        const kind = src[pos++];
        if (kind === 0x00) {
          skipLeb();
        } else if (kind === 0x01) {
          const rt = src[pos++];
          if (rt === 0x63 || rt === 0x64) skipLeb();
          const tf = readU32();
          skipLeb();
          if (tf & 0x01) skipLeb();
        } else if (kind === 0x02) {
          const flagPos = pos;
          const mf = readU32();
          if ((mf & 0x02) !== 0 && mf < 0x80) patchOffsets.push(flagPos);
          skipLeb();
          if (mf & 0x01) skipLeb();
        } else if (kind === 0x03) {
          const gt = src[pos++];
          if (gt === 0x63 || gt === 0x64) skipLeb();
          pos++;
        } else if (kind === 0x04) {
          pos++;
          skipLeb();
        } else {
          break;
        }
      }
    } else if (sectionId === 5) {
      const count = readU32();
      for (let i = 0; i < count && pos < sectionEnd; i++) {
        const flagPos = pos;
        const mf = readU32();
        if ((mf & 0x02) !== 0 && mf < 0x80) patchOffsets.push(flagPos);
        skipLeb();
        if (mf & 0x01) skipLeb();
      }
    }
    pos = sectionEnd;
  }

  if (patchOffsets.length === 0) return input;
  const out = new Uint8Array(src);
  for (let i = 0; i < patchOffsets.length; i++) {
    out[patchOffsets[i]] &= ~0x02;
  }
  return out;
}

/**
 * Builds the client-side script injected into `WebViewer`'s `index.html` `<head>`
 * so all relative and same-host `WebSocket`, `fetch`, `XMLHttpRequest`, and
 * `Worker` calls carry the sidecar gateway token (`?token=...`) without
 * corrupting valueless query parameters like `/model?total_bytes`, and so
 * `-pthread` `web_client.wasm` builds run cleanly in non-`crossOriginIsolated`
 * AuxPane iframes.
 * @param {string=} serverToken
 * @param {string=} serverSession
 * @param {boolean=} serverExplicitSession
 * @return {string}
 */
function buildClientBridgeScript(
  serverToken = '',
  serverSession = '',
  serverExplicitSession = false,
) {
  const preloadSrc = serverToken
    ? `/preload.js?token=${encodeURIComponent(serverToken)}`
    : '/preload.js';
  const effectiveSession =
    serverSession || (serverExplicitSession ? 'default' : '');
  const fallbackTokenLiteral = JSON.stringify(serverToken || '');
  const fallbackSessionLiteral = JSON.stringify(effectiveSession);
  const fallbackExplicitLiteral = serverExplicitSession ? 'true' : 'false';
  return `
<script src="${preloadSrc}"></script>
<script>
(function() {
  const params = new URLSearchParams(window.location.search);
  const token = params.get('token') || params.get('_sidecar_token') || ${fallbackTokenLiteral} || '';
  const explicitSession = params.get('session') || (${fallbackExplicitLiteral} ? ${fallbackSessionLiteral} : '');
  const convId = params.get('conversationId') || (!${fallbackExplicitLiteral} ? ${fallbackSessionLiteral} : '');
  const sessionParamName = explicitSession ? 'session' : (convId ? 'conversationId' : '');
  const sessionParamVal = explicitSession || convId || '';
  const isCustomScheme =
    window.location.protocol !== 'http:' && window.location.protocol !== 'https:';

  // Ensure sessionStorage never throws SecurityError under restricted custom schemes.
  try {
    void window.sessionStorage.length;
  } catch (_) {
    try {
      const memStore = new Map();
      Object.defineProperty(window, 'sessionStorage', {
        configurable: true,
        value: {
          get length() { return memStore.size; },
          key: function(i) { return Array.from(memStore.keys())[i] || null; },
          getItem: function(k) { return memStore.has(String(k)) ? memStore.get(String(k)) : null; },
          setItem: function(k, v) { memStore.set(String(k), String(v)); },
          removeItem: function(k) { memStore.delete(String(k)); },
          clear: function() { memStore.clear(); },
        },
      });
    } catch (_) {}
  }

  // On custom schemes (e.g. Antigravity's plugin://<id>-<port>/ inside an
  // https:// workbench), rewrite explicit http(s)://<window.location.host>/...
  // requests (such as PrimeWebSocketUrl and /drop) to relative same-scheme
  // paths so Chromium never blocks them as Mixed Content.
  function normalizeCustomSchemeUrl(rawUrl) {
    if (!isCustomScheme || typeof rawUrl !== 'string') return rawUrl;
    try {
      const parsed = new URL(rawUrl, window.location.href);
      if (
        (parsed.protocol === 'http:' || parsed.protocol === 'https:') &&
        parsed.host === window.location.host
      ) {
        if (parsed.pathname === '/ui' || parsed.pathname === '/state') {
          return '/_studio/ws/prime';
        }
        return (parsed.pathname || '/') + (parsed.search || '') + (parsed.hash || '');
      }
    } catch (_) {}
    return rawUrl;
  }

  function appendToken(rawUrl) {
    if (typeof rawUrl !== 'string') return rawUrl;
    rawUrl = normalizeCustomSchemeUrl(rawUrl);
    if (!token && !sessionParamVal) return rawUrl;
    try {
      const resolved = new URL(rawUrl, window.location.href);
      // Compare host rather than origin so ws:// and wss:// URLs targeting the
      // same host (window.location.host) also receive gateway auth & session params.
      if (resolved.host !== window.location.host && !rawUrl.startsWith('/')) {
        return rawUrl;
      }
      const additions = [];
      if (
        token &&
        !resolved.searchParams.has('token') &&
        !resolved.searchParams.has('_sidecar_token')
      ) {
        additions.push('token=' + encodeURIComponent(token));
      }
      const skipSession =
        resolved.pathname === '/_studio/ws/prime' ||
        resolved.pathname === '/preload.js';
      if (
        !skipSession &&
        sessionParamName &&
        sessionParamVal &&
        !resolved.searchParams.has('session') &&
        !resolved.searchParams.has('conversationId')
      ) {
        additions.push(sessionParamName + '=' + encodeURIComponent(sessionParamVal));
      }
      if (additions.length === 0) return rawUrl;
      const hashIdx = rawUrl.indexOf('#');
      const basePart = hashIdx === -1 ? rawUrl : rawUrl.slice(0, hashIdx);
      const hashPart = hashIdx === -1 ? '' : rawUrl.slice(hashIdx);
      const sep = basePart.includes('?') ? '&' : '?';
      return basePart + sep + additions.join('&') + hashPart;
    } catch (_) {
      return rawUrl;
    }
  }

  const origFetch = window.fetch;
  const openSockets = new Set();
  window.addEventListener('pagehide', function() {
    for (const ws of openSockets) {
      try { ws.close(1000, 'pagehide'); } catch (_) {}
    }
    openSockets.clear();
  });

  if (isCustomScheme) {
    // Under Antigravity's plugin:// iframe hosted inside an https://127.0.0.1
    // window, Chromium blocks ws:// WebSockets as Mixed Content and custom
    // schemes cannot upgrade to wss://. Tunnel WebSocket frames over same-origin
    // plugin:// fetch requests (/_studio/ws/*) to main.mjs instead.
    const textEncoder = new TextEncoder();
    const textDecoder = new TextDecoder('utf-8');
    const MAX_SEND_BATCH_BYTES = 16 * 1024 * 1024;

    function makeCloseEvent(code, reason, wasClean) {
      if (typeof CloseEvent === 'function') {
        return new CloseEvent('close', { code: code, reason: reason, wasClean: wasClean });
      }
      const ev = new Event('close');
      ev.code = code;
      ev.reason = reason;
      ev.wasClean = wasClean;
      return ev;
    }

    class HttpTunneledWebSocket extends EventTarget {
      constructor(url, protocols) {
        super();
        this.url = String(url);
        this.readyState = 0;
        this.bufferedAmount = 0;
        this.extensions = '';
        this.protocol = '';
        this.binaryType = 'blob';
        this._sessionId = '';
        this._sendQueue = [];
        this._sending = false;
        this._closeRequested = null;
        this._closeSent = false;
        this._closedEmitted = false;

        let targetPath = '/';
        try {
          const parsed = new URL(String(url), window.location.href);
          targetPath = (parsed.pathname || '/') + (parsed.search || '');
        } catch (_) {
          targetPath = String(url);
        }

        openSockets.add(this);
        this.addEventListener('close', () => { openSockets.delete(this); });
        this._connect(targetPath, protocols);
      }

      async _connect(targetPath, protocols) {
        try {
          const resp = await origFetch.call(window, appendToken('/_studio/ws/open'), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              target: targetPath,
              protocols: protocols === undefined ? null : protocols,
              session: explicitSession || undefined,
              conversationId: convId || undefined,
            }),
            cache: 'no-store',
          });
          if (!resp.ok) {
            this._failAndClose();
            return;
          }
          const info = await resp.json();
          if (!info || !info.id) {
            this._failAndClose();
            return;
          }
          this._sessionId = String(info.id);
          this.protocol = info.protocol ? String(info.protocol) : '';
          if (this._closeRequested) {
            await this._sendCloseHttp(this._closeRequested.code, this._closeRequested.reason);
            this._finalizeClose(this._closeRequested.code, this._closeRequested.reason, true);
            return;
          }
          this.readyState = 1;
          this.dispatchEvent(new Event('open'));
          this._pumpSend();
          this._pollLoop();
        } catch (_) {
          this._failAndClose();
        }
      }

      send(data) {
        if (this.readyState === 0) {
          throw new DOMException('Still in CONNECTING state', 'InvalidStateError');
        }
        if (this.readyState !== 1) return;

        // Copy ArrayBuffer / TypedArray views synchronously: Emscripten's
        // libwebsocket.js passes HEAPU8.subarray(...) backed by WASM stack
        // memory that C++ immediately overwrites after send() returns.
        if (typeof data === 'string') {
          const bytes = textEncoder.encode(data);
          this.bufferedAmount += bytes.byteLength;
          this._sendQueue.push({ opcode: 0x01, bytes: bytes, size: bytes.byteLength });
        } else if (data instanceof ArrayBuffer) {
          const bytes = new Uint8Array(data.slice(0));
          this.bufferedAmount += bytes.byteLength;
          this._sendQueue.push({ opcode: 0x02, bytes: bytes, size: bytes.byteLength });
        } else if (ArrayBuffer.isView(data)) {
          const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
          this.bufferedAmount += bytes.byteLength;
          this._sendQueue.push({ opcode: 0x02, bytes: bytes, size: bytes.byteLength });
        } else if (typeof Blob === 'function' && data instanceof Blob) {
          const size = data.size || 0;
          this.bufferedAmount += size;
          this._sendQueue.push({ opcode: 0x02, blob: data, size: size });
        } else {
          const bytes = textEncoder.encode(String(data));
          this.bufferedAmount += bytes.byteLength;
          this._sendQueue.push({ opcode: 0x01, bytes: bytes, size: bytes.byteLength });
        }
        this._pumpSend();
      }

      async _pumpSend() {
        if (this._sending || !this._sessionId) return;
        this._sending = true;
        try {
          while (this._sendQueue.length > 0 && !this._closedEmitted) {
            const batch = [];
            let packedBytes = 0;
            let payloadBytes = 0;
            while (this._sendQueue.length > 0) {
              const head = this._sendQueue[0];
              const estBytes = 5 + head.size;
              if (batch.length > 0 && packedBytes + estBytes > MAX_SEND_BATCH_BYTES) {
                break;
              }
              this._sendQueue.shift();
              const bytes = head.bytes
                ? head.bytes
                : new Uint8Array(await head.blob.arrayBuffer());
              batch.push({ opcode: head.opcode, bytes: bytes, accounted: head.size });
              packedBytes += 5 + bytes.byteLength;
              payloadBytes += head.size;
            }
            const packed = new Uint8Array(packedBytes);
            const view = new DataView(packed.buffer);
            let off = 0;
            for (let i = 0; i < batch.length; i++) {
              const item = batch[i];
              packed[off] = item.opcode;
              view.setUint32(off + 1, item.bytes.byteLength, false);
              packed.set(item.bytes, off + 5);
              off += 5 + item.bytes.byteLength;
            }
            this.bufferedAmount = Math.max(0, this.bufferedAmount - payloadBytes);
            const resp = await origFetch.call(
              window,
              appendToken('/_studio/ws/send?id=' + encodeURIComponent(this._sessionId)),
              {
                method: 'POST',
                headers: { 'Content-Type': 'application/octet-stream' },
                body: packed,
                cache: 'no-store',
              },
            );
            if (!resp.ok) {
              this._failAndClose();
              return;
            }
          }
          if (this._closeRequested && !this._closeSent) {
            await this._sendCloseHttp(this._closeRequested.code, this._closeRequested.reason);
            this._finalizeClose(this._closeRequested.code, this._closeRequested.reason, true);
          }
        } catch (_) {
          this._failAndClose();
        } finally {
          this._sending = false;
        }
      }

      async _pollLoop() {
        while (!this._closedEmitted && (this.readyState === 1 || this.readyState === 2)) {
          try {
            const resp = await origFetch.call(
              window,
              appendToken('/_studio/ws/poll?id=' + encodeURIComponent(this._sessionId)),
              { method: 'POST', cache: 'no-store' },
            );
            if (!resp.ok) {
              this._finalizeClose(1006, '', false);
              return;
            }
            const buf = await resp.arrayBuffer();
            if (buf.byteLength === 0) continue;
            const view = new DataView(buf);
            const u8 = new Uint8Array(buf);
            let off = 0;
            while (off + 5 <= buf.byteLength) {
              const frameType = u8[off];
              const len = view.getUint32(off + 1, false);
              if (off + 5 + len > buf.byteLength) break;
              const start = off + 5;
              const end = start + len;
              off = end;
              if (frameType === 0x08) {
                let code = 1005;
                let reason = '';
                if (len >= 2) {
                  code = view.getUint16(start, false);
                  reason = textDecoder.decode(u8.subarray(start + 2, end));
                }
                this._finalizeClose(code, reason, code !== 1006);
                return;
              }
              if (this.readyState !== 1) continue;
              if (frameType === 0x01) {
                const text = textDecoder.decode(u8.subarray(start, end));
                this.dispatchEvent(new MessageEvent('message', { data: text }));
              } else if (frameType === 0x02) {
                const slice = buf.slice(start, end);
                const payload =
                  this.binaryType === 'arraybuffer'
                    ? slice
                    : typeof Blob === 'function'
                      ? new Blob([slice])
                      : slice;
                this.dispatchEvent(new MessageEvent('message', { data: payload }));
              }
            }
          } catch (_) {
            if (!this._closedEmitted) {
              this._failAndClose();
            }
            return;
          }
        }
      }

      async _sendCloseHttp(code, reason) {
        if (this._closeSent || !this._sessionId) return;
        this._closeSent = true;
        try {
          await origFetch.call(
            window,
            appendToken('/_studio/ws/close?id=' + encodeURIComponent(this._sessionId)),
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ code: code, reason: reason }),
              cache: 'no-store',
              keepalive: true,
            },
          );
        } catch (_) {}
      }

      close(code, reason) {
        if (this.readyState === 2 || this.readyState === 3) return;
        const closeCode = typeof code === 'number' ? code : 1000;
        const closeReason = reason !== undefined ? String(reason) : '';
        this._closeRequested = { code: closeCode, reason: closeReason };
        this.readyState = 2;
        if (this._sessionId && !this._sending) {
          this._pumpSend();
        }
      }

      _failAndClose() {
        if (this._closedEmitted) return;
        this.readyState = 3;
        this.dispatchEvent(new Event('error'));
        this._finalizeClose(1006, '', false);
      }

      _finalizeClose(code, reason, wasClean) {
        if (this._closedEmitted) return;
        this._closedEmitted = true;
        this.readyState = 3;
        this._sendQueue.length = 0;
        this.bufferedAmount = 0;
        this.dispatchEvent(makeCloseEvent(code, reason, wasClean));
      }
    }

    for (const evtName of ['open', 'message', 'error', 'close']) {
      const slot = '_on_' + evtName;
      Object.defineProperty(HttpTunneledWebSocket.prototype, 'on' + evtName, {
        configurable: true,
        enumerable: true,
        get: function() { return this[slot] || null; },
        set: function(fn) {
          if (this[slot]) {
            this.removeEventListener(evtName, this[slot]);
          }
          if (typeof fn === 'function') {
            this[slot] = fn;
            this.addEventListener(evtName, fn);
          } else {
            this[slot] = null;
          }
        },
      });
    }

    HttpTunneledWebSocket.CONNECTING = 0;
    HttpTunneledWebSocket.OPEN = 1;
    HttpTunneledWebSocket.CLOSING = 2;
    HttpTunneledWebSocket.CLOSED = 3;
    HttpTunneledWebSocket.prototype.CONNECTING = 0;
    HttpTunneledWebSocket.prototype.OPEN = 1;
    HttpTunneledWebSocket.prototype.CLOSING = 2;
    HttpTunneledWebSocket.prototype.CLOSED = 3;
    window.WebSocket = HttpTunneledWebSocket;
  } else {
    // Wrap WebSocket so /state, /ui, and /drop carry ?token=..., and so the
    // page's sockets get a clean close frame when the iframe is reloaded or
    // torn down (otherwise the server may keep a ghost controller for this sid).
    const OrigWebSocket = window.WebSocket;
    function PatchedWebSocket(url, protocols) {
      const patchedUrl = appendToken(String(url));
      const ws = protocols !== undefined
        ? new OrigWebSocket(patchedUrl, protocols)
        : new OrigWebSocket(patchedUrl);
      openSockets.add(ws);
      ws.addEventListener('close', function() { openSockets.delete(ws); });
      return ws;
    }
    PatchedWebSocket.prototype = OrigWebSocket.prototype;
    PatchedWebSocket.CONNECTING = OrigWebSocket.CONNECTING;
    PatchedWebSocket.OPEN = OrigWebSocket.OPEN;
    PatchedWebSocket.CLOSING = OrigWebSocket.CLOSING;
    PatchedWebSocket.CLOSED = OrigWebSocket.CLOSED;
    window.WebSocket = PatchedWebSocket;
  }

  // Wrap fetch so /model, /model?total_bytes, /assets/*, /_studio/* carry ?token=...
  window.fetch = function(input, init) {
    if (typeof input === 'string') {
      input = appendToken(input);
    } else if (input instanceof URL) {
      input = appendToken(input.toString());
    }
    return origFetch.call(this, input, init);
  };

  // Wrap XMLHttpRequest.open for Emscripten WASM asset fetches and PrimeWebSocketUrl.
  const origXhrOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function(method, url, ...rest) {
    return origXhrOpen.call(this, method, appendToken(String(url)), ...rest);
  };

  // Wrap Worker so same-host worker scripts carry ?token=... and non-isolated
  // iframes do not throw DataCloneError if Emscripten posts unshared wasmMemory.
  if (typeof window.Worker === 'function') {
    const OrigWorker = window.Worker;
    function PatchedWorker(scriptUrl, options) {
      const patchedUrl =
        scriptUrl instanceof URL
          ? appendToken(scriptUrl.toString())
          : appendToken(String(scriptUrl));
      let worker;
      try {
        worker =
          options !== undefined
            ? new OrigWorker(patchedUrl, options)
            : new OrigWorker(patchedUrl);
      } catch (err) {
        if (!isCustomScheme && typeof SharedArrayBuffer !== 'undefined') {
          throw err;
        }
        const stub = new EventTarget();
        stub.onmessage = null;
        stub.onerror = null;
        stub.terminate = function() {};
        stub.postMessage = function(msg) {
          if (msg && typeof msg === 'object' && 'wasmMemory' in msg) {
            Promise.resolve().then(function() {
              const ev = new MessageEvent('message', { data: { cmd: 'loaded' } });
              if (typeof stub.onmessage === 'function') stub.onmessage(ev);
              stub.dispatchEvent(ev);
            });
          }
        };
        return stub;
      }
      if (typeof SharedArrayBuffer === 'undefined') {
        const origPostMessage = worker.postMessage.bind(worker);
        worker.postMessage = function(msg, transfer) {
          if (msg && typeof msg === 'object' && 'wasmMemory' in msg) {
            Promise.resolve().then(function() {
              const ev = new MessageEvent('message', { data: { cmd: 'loaded' } });
              if (typeof worker.onmessage === 'function') worker.onmessage(ev);
              worker.dispatchEvent(ev);
            });
            return;
          }
          return transfer !== undefined
            ? origPostMessage(msg, transfer)
            : origPostMessage(msg);
        };
      }
      return worker;
    }
    Object.setPrototypeOf(PatchedWorker, OrigWorker);
    PatchedWorker.prototype = OrigWorker.prototype;
    window.Worker = PatchedWorker;
  }

  // Fallback for non-crossOriginIsolated AuxPane iframes (SharedArrayBuffer
  // unavailable) when loading external py.mujoco.org -pthread WASM builds.
  if (typeof SharedArrayBuffer === 'undefined' && typeof WebAssembly === 'object') {
    ${stripWasmSharedMemoryFlag.toString()}

    if (typeof WebAssembly.Memory === 'function') {
      const OrigMemory = WebAssembly.Memory;
      function PatchedMemory(desc) {
        if (desc && desc.shared) {
          desc = Object.assign({}, desc, { shared: false });
        }
        return new OrigMemory(desc);
      }
      Object.setPrototypeOf(PatchedMemory, OrigMemory);
      PatchedMemory.prototype = OrigMemory.prototype;
      WebAssembly.Memory = PatchedMemory;
    }

    if (typeof WebAssembly.Module === 'function') {
      const OrigModule = WebAssembly.Module;
      function PatchedModule(bytes) {
        return new OrigModule(stripWasmSharedMemoryFlag(bytes));
      }
      Object.setPrototypeOf(PatchedModule, OrigModule);
      PatchedModule.prototype = OrigModule.prototype;
      WebAssembly.Module = PatchedModule;
    }

    if (typeof WebAssembly.compile === 'function') {
      const origCompile = WebAssembly.compile;
      WebAssembly.compile = function(bytes, ...rest) {
        return origCompile.call(
          WebAssembly,
          stripWasmSharedMemoryFlag(bytes),
          ...rest,
        );
      };
    }

    if (typeof WebAssembly.instantiate === 'function') {
      const origInstantiate = WebAssembly.instantiate;
      WebAssembly.instantiate = function(source, ...rest) {
        if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
          source = stripWasmSharedMemoryFlag(source);
        }
        return origInstantiate.call(WebAssembly, source, ...rest);
      };
    }

    if (typeof WebAssembly.compileStreaming === 'function') {
      WebAssembly.compileStreaming = function(source, ...rest) {
        return Promise.resolve(source)
          .then(function(resp) { return resp.arrayBuffer(); })
          .then(function(buf) { return WebAssembly.compile(buf, ...rest); });
      };
    }

    if (typeof WebAssembly.instantiateStreaming === 'function') {
      WebAssembly.instantiateStreaming = function(source, ...rest) {
        return Promise.resolve(source)
          .then(function(resp) { return resp.arrayBuffer(); })
          .then(function(buf) { return WebAssembly.instantiate(buf, ...rest); });
      };
    }

    if (typeof Atomics === 'object' && typeof Atomics.waitAsync === 'function') {
      const origWaitAsync = Atomics.waitAsync;
      Atomics.waitAsync = function(typedArray, index, value, timeout) {
        if (
          typeof SharedArrayBuffer === 'undefined' ||
          !typedArray ||
          !(typedArray.buffer instanceof SharedArrayBuffer)
        ) {
          return { async: true, value: new Promise(function() {}) };
        }
        return origWaitAsync.call(Atomics, typedArray, index, value, timeout);
      };
    }
  }

  // Listen for daemon restarts via SSE (or JSON polling on custom schemes like
  // plugin:// where streaming EventSource is unsupported).
  let currentPid = null;
  function handleStudioEvent(msg) {
    if (!msg || typeof msg !== 'object') return;
    if (msg.event === 'session_started') {
      if (currentPid !== null && msg.pid && msg.pid !== currentPid) {
        window.location.reload();
      }
      if (msg.pid) currentPid = msg.pid;
    } else if (msg.event === 'session_stopped') {
      if (currentPid !== null) {
        window.location.reload();
      }
    }
  }

  if (!isCustomScheme && typeof EventSource === 'function') {
    try {
      const es = new EventSource(appendToken('/_studio/events'));
      es.onmessage = function(ev) {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.event === 'connected' && msg.pid && currentPid === null) {
            currentPid = msg.pid;
          }
          handleStudioEvent(msg);
        } catch (_) {}
      };
    } catch (_) {}
  } else {
    let sinceSeq = null;
    async function pollStudioEvents() {
      try {
        const suffix = sinceSeq !== null ? '&since=' + encodeURIComponent(String(sinceSeq)) : '';
        const resp = await origFetch.call(
          window,
          appendToken('/_studio/events?poll=1' + suffix),
          { cache: 'no-store' },
        );
        if (resp.ok) {
          const data = await resp.json();
          if (data && typeof data === 'object') {
            if (currentPid === null && data.state && data.state.pid) {
              currentPid = data.state.pid;
            } else if (
              currentPid !== null &&
              data.state &&
              ((data.state.pid && data.state.pid !== currentPid) ||
                !data.state.http_port)
            ) {
              window.location.reload();
              return;
            }
            if (typeof data.seq === 'number') {
              sinceSeq = data.seq;
            }
            if (Array.isArray(data.events)) {
              for (let i = 0; i < data.events.length; i++) {
                handleStudioEvent(data.events[i]);
              }
            }
          }
        }
      } catch (_) {}
    }
    pollStudioEvents();
    const evPollTimer = setInterval(pollStudioEvents, 1000);
    if (evPollTimer && typeof evPollTimer.unref === 'function') {
      evPollTimer.unref();
    }
  }
  if (explicitSession && convId && explicitSession !== convId) {
    const mountReturnPill = function() {
      if (document.getElementById('__mj_studio_session_pill')) return;
      const pill = document.createElement('div');
      pill.id = '__mj_studio_session_pill';
      pill.style.cssText = [
        'position:fixed',
        'right:12px',
        'bottom:12px',
        'z-index:2147483646',
        'background:rgba(22,27,34,0.88)',
        'color:#e6edf3',
        'border:1px solid #30363d',
        'border-radius:999px',
        'padding:4px 10px',
        'display:flex',
        'align-items:center',
        'gap:8px',
        'font:11px/1.3 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif',
      ].join(';');
      const label = document.createElement('span');
      label.textContent = 'Viewing: ' + explicitSession.slice(0, 12);
      const backBtn = document.createElement('button');
      backBtn.type = 'button';
      backBtn.textContent = 'This chat';
      backBtn.style.cssText = [
        'background:#58a6ff',
        'color:#0d1117',
        'border:none',
        'border-radius:999px',
        'padding:2px 8px',
        'font-size:11px',
        'font-weight:600',
        'cursor:pointer',
      ].join(';');
      backBtn.onclick = function() {
        const next = new URLSearchParams(window.location.search);
        next.delete('session');
        if (token && !next.get('token') && !next.get('_sidecar_token')) {
          next.set('token', token);
        }
        next.set('conversationId', convId);
        window.location.href = '/?' + next.toString();
      };
      pill.appendChild(label);
      pill.appendChild(backBtn);
      (document.body || document.documentElement).appendChild(pill);
    };
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', mountReturnPill);
    } else {
      mountReturnPill();
    }
  }
})();
</script>
`;
}

/**
 * Builds the `0x0` hidden-pane visibility gate replacing eager `<script async src="web_client.js">`
 * so pre-warmed or collapsed AuxPane iframes neither allocate WASM/WebGL2 nor
 * occupy the single `/ui` controller slot while hidden.
 * @param {string} webClientSrc
 * @return {string}
 */
function buildVisibilityGatedWebClientScript(webClientSrc) {
  const clientSrcLiteral = JSON.stringify(webClientSrc);
  return `<script id="__mj_studio_visibility_gate">
(function() {
  // web_client.cc falls back to sessionStorage.getItem('mjwv_sid'), which is
  // shared across all same-origin AuxPane iframes in the same browser tab and
  // makes web_server.py treat panes from different conversations as one client
  // (ignoring "Request control" and "Steal control"). Pre-populating
  // Module.session_id from window.name gives each iframe its own session id
  // that still persists when that iframe reloads.
  if (window.Module && !window.Module.session_id) {
    try {
      const prefix = 'mjwv_sid:';
      if (typeof window.name !== 'string' || window.name.indexOf(prefix) !== 0) {
        window.name =
          prefix + Date.now().toString(36) + Math.random().toString(36).slice(2);
      }
      window.Module.session_id = window.name.slice(prefix.length);
    } catch (_) {
      window.Module.session_id =
        Date.now().toString(36) + Math.random().toString(36).slice(2);
    }
  }
  if (typeof window.fitCanvas === 'function') {
    const origFitCanvas = window.fitCanvas;
    window.fitCanvas = function() {
      if (window.innerWidth <= 0 || window.innerHeight <= 0) return;
      return origFitCanvas.apply(this, arguments);
    };
  }
  const MIN_PANE_PX = 32;
  const COLLAPSE_RELOAD_MS = 600;
  const clientSrc = ${clientSrcLiteral};
  let booted = false;
  let collapseTimer = null;

  function isPaneVisible() {
    return (
      window.innerWidth >= MIN_PANE_PX &&
      window.innerHeight >= MIN_PANE_PX &&
      document.visibilityState !== 'hidden'
    );
  }

  function checkVisibilityGate() {
    if (!booted) {
      if (!isPaneVisible()) return;
      booted = true;
      if (typeof window.fitCanvas === 'function') window.fitCanvas();
      const s = document.createElement('script');
      s.async = true;
      s.src = clientSrc;
      (document.body || document.documentElement).appendChild(s);
      return;
    }
    if (window.innerWidth === 0 && window.innerHeight === 0) {
      if (!collapseTimer) {
        collapseTimer = setTimeout(function() {
          if (window.innerWidth === 0 && window.innerHeight === 0) {
            window.location.reload();
          }
        }, COLLAPSE_RELOAD_MS);
      }
    } else if (collapseTimer) {
      clearTimeout(collapseTimer);
      collapseTimer = null;
    }
  }

  window.addEventListener('resize', checkVisibilityGate);
  document.addEventListener('visibilitychange', checkVisibilityGate);
  checkVisibilityGate();
})();
</script>`;
}

/**
 * Strips sidecar auth query parameters from `rawUrl` while preserving raw
 * valueless parameters such as `?total_bytes`.
 * @param {string} rawUrl
 * @return {string}
 */
export function stripSidecarAuthParams(rawUrl) {
  const qIndex = rawUrl.indexOf('?');
  if (qIndex === -1) {
    return rawUrl;
  }
  const pathname = rawUrl.slice(0, qIndex);
  const rawQuery = rawUrl.slice(qIndex + 1);
  const keptSegments = [];
  for (const segment of rawQuery.split('&')) {
    if (!segment) continue;
    const eqIdx = segment.indexOf('=');
    const rawKey = eqIdx === -1 ? segment : segment.slice(0, eqIdx);
    let key = rawKey;
    try {
      key = decodeURIComponent(rawKey);
    } catch (_) {}
    if (!STRIPPED_QUERY_PARAMS.has(key)) {
      if (segment === 'total_bytes=') {
        keptSegments.push('total_bytes');
      } else {
        keptSegments.push(segment);
      }
    }
  }
  return keptSegments.length > 0
    ? `${pathname}?${keptSegments.join('&')}`
    : pathname;
}

/**
 * Injects the preload & token-forwarding script and `0x0` hidden-pane
 * visibility gate into `WebViewer`'s `index.html`, and appends `?token=...` to
 * static asset links so cross-site iframes work when third-party cookies are
 * blocked.
 * @param {string} html
 * @param {string=} serverToken
 * @param {string=} serverSession
 * @param {boolean=} serverExplicitSession
 * @return {string}
 */
export function injectClientBridgeIntoHtml(
  html,
  serverToken = '',
  serverSession = '',
  serverExplicitSession = false,
) {
  if (html.includes('/preload.js')) {
    return html;
  }
  const qsParts = [];
  if (serverToken) {
    qsParts.push(`token=${encodeURIComponent(serverToken)}`);
  }
  const effectiveSession =
    serverSession || (serverExplicitSession ? 'default' : '');
  if (effectiveSession) {
    const paramName = serverExplicitSession ? 'session' : 'conversationId';
    qsParts.push(`${paramName}=${encodeURIComponent(effectiveSession)}`);
  }
  const qs = qsParts.length > 0 ? `?${qsParts.join('&')}` : '';
  let transformed = html;
  if (qs) {
    transformed = transformed.replace(
      /href="favicon\.ico"/g,
      `href="favicon.ico${qs}"`,
    );
  }
  transformed = transformed.replace(
    /<script\b[^>]*\bsrc=["']web_client\.js([^"']*)["'][^>]*>\s*<\/script>/gi,
    (_match, existingSuffix) => {
      const suffix = existingSuffix || qs;
      return buildVisibilityGatedWebClientScript(`web_client.js${suffix}`);
    },
  );
  const bridgeScript = buildClientBridgeScript(
    serverToken,
    serverSession,
    serverExplicitSession,
  );
  const headMatch = transformed.match(/<head[^>]*>/i);
  if (headMatch && headMatch.index !== undefined) {
    const insertPos = headMatch.index + headMatch[0].length;
    return (
      transformed.slice(0, insertPos) +
      bridgeScript +
      transformed.slice(insertPos)
    );
  }
  return bridgeScript + transformed;
}

/**
 * Keys a WebSocket tunnel by target port, path, and Studio session id (`?sid=`),
 * so a page that reloads replaces its own stale tunnel without interfering with
 * tunnels connected to other sessions' daemons. Returns null without a sid.
 * @param {string} cleanPath
 * @param {number=} targetPort
 * @return {?string}
 */
export function tunnelKeyFor(cleanPath, targetPort = 0) {
  try {
    const url = new URL(cleanPath, 'http://127.0.0.1');
    const sid = url.searchParams.get('sid');
    if (!sid) return null;
    const prefix = targetPort > 0 ? `${targetPort}:` : '';
    return `${prefix}${url.pathname}?sid=${sid}`;
  } catch (_) {
    return null;
  }
}

/**
 * Extracts the requested session key and whether it was an explicit `?session=`
 * override from request body, query params, or same-host `Referer` URL.
 * @param {!http.IncomingMessage} req
 * @param {!Object=} body
 * @return {{sessionKey: string, explicit: boolean, rawSession: string}}
 */
export function extractRequestSession(req, body = null) {
  if (body && typeof body === 'object') {
    if (typeof body.session === 'string' && body.session.trim()) {
      return {
        sessionKey: sanitizeSessionId(body.session),
        explicit: true,
        rawSession: body.session.trim(),
      };
    }
    if (typeof body.conversationId === 'string' && body.conversationId.trim()) {
      return {
        sessionKey: sanitizeSessionId(body.conversationId),
        explicit: false,
        rawSession: body.conversationId.trim(),
      };
    }
  }
  try {
    const parsed = new URL(req.url || '/', 'http://127.0.0.1');
    const explicitParam = parsed.searchParams.get('session');
    if (explicitParam !== null && explicitParam.trim() !== '') {
      return {
        sessionKey: sanitizeSessionId(explicitParam),
        explicit: true,
        rawSession: explicitParam.trim(),
      };
    }
    const convParam = parsed.searchParams.get('conversationId');
    if (convParam !== null && convParam.trim() !== '') {
      return {
        sessionKey: sanitizeSessionId(convParam),
        explicit: false,
        rawSession: convParam.trim(),
      };
    }
  } catch (_) {}

  const referer = req.headers && req.headers.referer;
  if (typeof referer === 'string' && referer) {
    try {
      const refUrl = new URL(referer);
      const reqHost = req.headers && req.headers.host;
      if (reqHost && refUrl.host === String(reqHost).toLowerCase()) {
        const refExplicit = refUrl.searchParams.get('session');
        if (refExplicit !== null && refExplicit.trim() !== '') {
          return {
            sessionKey: sanitizeSessionId(refExplicit),
            explicit: true,
            rawSession: refExplicit.trim(),
          };
        }
        const refConv = refUrl.searchParams.get('conversationId');
        if (refConv !== null && refConv.trim() !== '') {
          return {
            sessionKey: sanitizeSessionId(refConv),
            explicit: false,
            rawSession: refConv.trim(),
          };
        }
      }
    } catch (_) {}
  }

  return { sessionKey: '', explicit: false, rawSession: '' };
}

/**
 * Extracts any sidecar token present on the incoming request (either from
 * `X-Sidecar-Token` injected by the sidecar gateway or `?token=` in `req.url`).
 * @param {!http.IncomingMessage} req
 * @return {string}
 */
function extractRequestToken(req) {
  const headerToken = req.headers['x-sidecar-token'];
  if (typeof headerToken === 'string' && headerToken) {
    return headerToken;
  }
  try {
    const parsed = new URL(req.url || '/', 'http://127.0.0.1');
    return (
      parsed.searchParams.get('token') ||
      parsed.searchParams.get('_sidecar_token') ||
      ''
    );
  } catch (_) {
    return '';
  }
}

/**
 * Resolves the expected sidecar gateway auth token from explicit options or
 * the sidecar environment (`ANTIGRAVITY_SIDECAR_UI_TOKEN`, falling back to
 * `SIDECAR_TOKEN`).
 * @param {!Object=} options
 * @param {!Object=} env
 * @return {string}
 */
export function resolveExpectedSidecarToken(options = {}, env = process.env) {
  if (options && options.token !== undefined) {
    return String(options.token || '');
  }
  return String(
    (env && (env.ANTIGRAVITY_SIDECAR_UI_TOKEN || env.SIDECAR_TOKEN)) || '',
  );
}

/**
 * Checks whether an incoming request carries a valid sidecar token when a
 * sidecar token is configured.
 * @param {!http.IncomingMessage} req
 * @param {string} expectedToken
 * @return {boolean}
 */
function verifySidecarAuth(req, expectedToken) {
  if (!expectedToken) {
    return true;
  }
  const actualToken = extractRequestToken(req);
  if (!actualToken) {
    return false;
  }
  const expectedDigest = crypto
    .createHash('sha256')
    .update(expectedToken, 'utf-8')
    .digest();
  const actualDigest = crypto
    .createHash('sha256')
    .update(actualToken, 'utf-8')
    .digest();
  return crypto.timingSafeEqual(actualDigest, expectedDigest);
}

/**
 * Returns true if `rawHost` is absent or specifies a loopback hostname.
 * @param {*} rawHost
 * @return {boolean}
 */
function isLoopbackHostHeader(rawHost) {
  const trimmed = String(rawHost || '').trim();
  if (!trimmed) return true;
  if (/[@/\\?#\s]/.test(trimmed)) return false;
  try {
    const parsed = new URL(`http://${trimmed}`);
    if (parsed.username || parsed.password) return false;
    const host = parsed.hostname.toLowerCase();
    return host === '127.0.0.1' || host === 'localhost' || host === '[::1]';
  } catch (_) {
    return false;
  }
}

/**
 * Validates that an HTTP request-target starts with `/` and has no control or
 * whitespace characters.
 * @param {*} targetPath
 * @return {boolean}
 */
function isSafeHttpRequestTarget(targetPath) {
  return (
    typeof targetPath === 'string' &&
    targetPath.startsWith('/') &&
    !/[\r\n\0\s]/.test(targetPath)
  );
}

/**
 * Validates WebSocket subprotocol entries against RFC 6455 token characters.
 * @param {*} protocols
 * @return {{ok: boolean, list: !Array<string>}}
 */
function validateWsProtocols(protocols) {
  if (protocols === undefined || protocols === null || protocols === '') {
    return { ok: true, list: [] };
  }
  const items =
    typeof protocols === 'string'
      ? [protocols]
      : Array.isArray(protocols)
        ? protocols
        : null;
  if (!items || items.length > 32) {
    return { ok: false, list: [] };
  }
  const seen = new Set();
  const list = [];
  for (const item of items) {
    if (
      typeof item !== 'string' ||
      item.length === 0 ||
      item.length > 256 ||
      !WS_PROTOCOL_TOKEN_RE.test(item) ||
      seen.has(item)
    ) {
      return { ok: false, list: [] };
    }
    seen.add(item);
    list.push(item);
  }
  return { ok: true, list };
}

/**
 * Reads a JSON object body from an HTTP request with a strict byte cap.
 * Rejects with `PayloadTooLargeError` when the body exceeds `maxBytes`.
 * @param {!http.IncomingMessage} req
 * @param {number=} maxBytes
 * @return {!Promise<!Object>}
 */
async function readJsonBody(req, maxBytes = MAX_JSON_BODY_BYTES) {
  const raw = await readRawBody(req, maxBytes);
  if (raw.length === 0) {
    return {};
  }
  try {
    const parsed = JSON.parse(raw.toString('utf-8'));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? parsed
      : {};
  } catch (_) {
    return {};
  }
}

/**
 * Reads a raw binary body from an HTTP request with a strict byte cap.
 * Rejects with `PayloadTooLargeError` when the body exceeds `maxBytes`.
 * @param {!http.IncomingMessage} req
 * @param {number=} maxBytes
 * @return {!Promise<!Buffer>}
 */
function readRawBody(req, maxBytes = MAX_WS_SEND_BODY_BYTES) {
  return new Promise((resolve, reject) => {
    const rawLen = req.headers && req.headers['content-length'];
    if (rawLen !== undefined) {
      const trimmed = String(rawLen).trim();
      const declared = Number(trimmed);
      if (trimmed !== '' && Number.isFinite(declared) && declared > maxBytes) {
        reject(new PayloadTooLargeError(maxBytes));
        return;
      }
    }
    const chunks = [];
    let totalBytes = 0;
    let settled = false;
    const finish = (err, buf) => {
      if (settled) return;
      settled = true;
      req.removeListener('data', onData);
      req.removeListener('end', onEnd);
      req.removeListener('error', onError);
      if (err) {
        reject(err);
      } else {
        resolve(buf);
      }
    };
    const onData = (chunk) => {
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      totalBytes += buf.length;
      if (totalBytes > maxBytes) {
        chunks.length = 0;
        req.pause();
        finish(new PayloadTooLargeError(maxBytes));
        return;
      }
      chunks.push(buf);
    };
    const onEnd = () => finish(null, Buffer.concat(chunks, totalBytes));
    const onError = () => finish(null, Buffer.alloc(0));
    req.on('data', onData);
    req.on('end', onEnd);
    req.on('error', onError);
  });
}

/**
 * Encodes a masked client-to-server RFC 6455 WebSocket frame.
 * @param {number} opcode
 * @param {!Buffer|!Uint8Array} payload
 * @return {!Buffer}
 */
function encodeWsClientFrame(opcode, payload) {
  const len = payload.length;
  let headerLen = 2;
  if (len >= 65536) {
    headerLen = 10;
  } else if (len >= 126) {
    headerLen = 4;
  }
  const out = Buffer.allocUnsafe(headerLen + 4 + len);
  out[0] = 0x80 | (opcode & 0x0f);
  if (len < 126) {
    out[1] = 0x80 | len;
  } else if (len < 65536) {
    out[1] = 0x80 | 126;
    out.writeUInt16BE(len, 2);
  } else {
    out[1] = 0x80 | 127;
    out.writeBigUInt64BE(BigInt(len), 2);
  }
  const mask = crypto.randomBytes(4);
  mask.copy(out, headerLen);
  const dataOffset = headerLen + 4;
  for (let i = 0; i < len; i++) {
    out[dataOffset + i] = payload[i] ^ mask[i & 3];
  }
  return out;
}

/**
 * Sends a JSON HTTP response.
 * @param {!http.ServerResponse} res
 * @param {number} statusCode
 * @param {!Object} payload
 */
function sendJson(res, statusCode, payload) {
  const body = Buffer.from(JSON.stringify(payload, null, 2), 'utf-8');
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': String(body.length),
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

/**
 * Creates and starts the MuJoCo Studio Web sidecar server.
 * @param {!Object=} options
 * @return {!Promise<{server: !http.Server, port: number, state: !Object, sessions: !Map<string, !Object>, close: function(): !Promise<void>}>}
 */
export async function startStudioSidecarServer(options = {}) {
  const expectedToken = resolveExpectedSidecarToken(options);
  const maxSessions = resolveMaxSessions(options);
  const maxJsonBodyBytes = resolvePositiveByteLimit(
    options.maxJsonBodyBytes,
    MAX_JSON_BODY_BYTES,
  );
  const maxWsPollBodyBytes = resolvePositiveByteLimit(
    options.maxWsPollBodyBytes,
    MAX_WS_POLL_BODY_BYTES,
  );
  const maxWsSendBodyBytes = resolvePositiveByteLimit(
    options.maxWsSendBodyBytes,
    MAX_WS_SEND_BODY_BYTES,
  );
  const maxWsDropBodyBytes = resolvePositiveByteLimit(
    options.maxWsDropBodyBytes,
    MAX_WS_DROP_BODY_BYTES,
  );
  const maxHtmlProxyBytes = resolvePositiveByteLimit(
    options.maxHtmlProxyBytes,
    MAX_HTML_PROXY_BYTES,
  );
  const maxSnapshotBytes = resolvePositiveByteLimit(
    options.maxSnapshotBytes,
    MAX_SNAPSHOT_BYTES,
  );
  const notifyToken = String(
    options.notifyToken || crypto.randomBytes(16).toString('hex'),
  );
  const requireNotifyToken =
    options.requireNotifyToken !== undefined
      ? Boolean(options.requireNotifyToken)
      : !options.disableSdk;
  /** @type {!Map<string, function(): void>} tunnel key -> teardown */
  const wsTunnels = new Map();
  /** @type {!Set<function(): void>} active raw WS upgrade teardowns */
  const activeUpgradeTeardowns = new Set();
  /** @type {!Map<string, !Object>} session id -> HTTP-tunneled WS session */
  const httpWsSessions = new Map();
  /** @type {!Map<string, !Set<symbol>>} sessionKey -> active viewer WS tokens */
  const activeViewersBySession = new Map();
  /** @type {!Set<string>} in-flight LRU shutdown keys (`sid:pid:port`) */
  const evictingKeys = new Set();
  /** @type {!Map<string, {pid: number, started_at: number, instance_id: string}>} */
  const evictedDiskSnapshots = new Map();
  let activityClock = 0;

  function nextActivityTick() {
    const now = Date.now();
    activityClock = Math.max(now, activityClock + 1);
    return activityClock;
  }

  function normalizeStartedAtMs(raw) {
    const n = Number(raw || 0);
    if (!Number.isFinite(n) || n <= 0) return 0;
    return n > 1e11 ? Math.floor(n) : Math.floor(n * 1000);
  }

  function createEmptySessionState(sessionId = '') {
    return {
      session_id: sessionId,
      instance_id: '',
      pid: 0,
      http_port: 0,
      control_port: 0,
      workspace_dir: '',
      workspace_name: '',
      runtime_dir: '',
      status_file: '',
      snapshot_file: '',
      scene_source: '',
      started_at: 0,
      last_active_ms: 0,
      max_sessions: null,
    };
  }

  // Legacy default session state (kept as `state` for backward compatibility).
  const state = createEmptySessionState('');
  state.http_port = Number(options.initialHttpPort || 0);
  state.control_port = Number(options.initialControlPort || 0);
  state.workspace_dir = options.initialWorkspaceDir || '';
  state.workspace_name = state.workspace_dir
    ? path.basename(state.workspace_dir)
    : '';

  /** @type {!Map<string, !Object>} sanitized session_id -> session state */
  const sessions = new Map();
  /** @type {!Map<string, string>} sessionKey -> control token read from disk */
  const controlTokensBySession = new Map();
  /** @type {!Map<string, number>} disk-backed session ID -> observed PID */
  const diskBackedSessionPids = new Map();
  /** @type {?number} observed PID when legacy state came from disk */
  let diskBackedLegacyPid = null;
  const isolatedPidNamespace =
    options.isolatedPidNamespace !== undefined
      ? Boolean(options.isolatedPidNamespace)
      : isInIsolatedPidNamespace();
  const checkPidLiveness =
    options.checkPidLiveness !== false && !isolatedPidNamespace;

  /** @type {!Set<{res: !http.ServerResponse, requestedKey: string, explicit: boolean}>} */
  const sseClients = new Set();
  let eventSeq = 0;
  /** @type {!Map<string, !Array<{seq: number, payload: !Object}>>} */
  const eventHistoryBySession = new Map();

  function getEventHistory(sessionKey) {
    const key = sessionKey || '';
    let history = eventHistoryBySession.get(key);
    if (!history) {
      history = [];
      eventHistoryBySession.set(key, history);
    }
    return history;
  }

  function hasActiveNamedSession(sessionKey) {
    if (!sessionKey) return false;
    const entry = sessions.get(sessionKey);
    return Boolean(entry && entry.http_port > 0);
  }

  function touchSession(sessionKey) {
    const key = sessionKey || '';
    const entry = key ? sessions.get(key) : state;
    if (entry && entry.http_port > 0) {
      entry.last_active_ms = nextActivityTick();
    }
  }

  function hasActiveViewers(sessionKey) {
    const set = activeViewersBySession.get(sessionKey || '');
    return Boolean(set && set.size > 0);
  }

  function addActiveViewer(sessionKey) {
    const key = sessionKey || '';
    let set = activeViewersBySession.get(key);
    if (!set) {
      set = new Set();
      activeViewersBySession.set(key, set);
    }
    const tok = Symbol('viewer');
    set.add(tok);
    touchSession(key);
    let released = false;
    return () => {
      if (released) return;
      released = true;
      const cur = activeViewersBySession.get(key);
      if (cur) {
        cur.delete(tok);
        if (cur.size === 0) {
          activeViewersBySession.delete(key);
        }
      }
      touchSession(key);
    };
  }

  function broadcastSse(payload, targetKey = '') {
    const key = targetKey || '';
    eventSeq += 1;
    const history = getEventHistory(key);
    history.push({ seq: eventSeq, payload });
    if (history.length > 64) {
      history.shift();
    }
    const data = `data: ${JSON.stringify(payload)}\n\n`;
    for (const client of sseClients) {
      const matchesExact = client.requestedKey === key;
      const matchesLegacyFallback =
        key === '' &&
        !client.explicit &&
        (!client.requestedKey || !hasActiveNamedSession(client.requestedKey));
      if (!matchesExact && !matchesLegacyFallback) {
        continue;
      }
      try {
        client.res.write(data);
      } catch (_) {
        sseClients.delete(client);
      }
    }
  }

  function openUpstreamWsSession(
    targetPort,
    cleanPath,
    protocols,
    sessionKey = '',
    upstreamPathname = '',
  ) {
    return new Promise((resolve) => {
      const protoCheck = validateWsProtocols(protocols);
      if (!isSafeHttpRequestTarget(cleanPath) || !protoCheck.ok) {
        resolve({ ok: false, status: 400 });
        return;
      }
      const sessionId = crypto.randomBytes(16).toString('hex');
      const tunnelKey = tunnelKeyFor(cleanPath, targetPort);
      if (tunnelKey) {
        const previous = wsTunnels.get(tunnelKey);
        if (previous) {
          previous();
        }
      }

      const upstreamSocket = net.connect({ host: '127.0.0.1', port: targetPort });
      upstreamSocket.setNoDelay(true);

      let handshakeDone = false;
      let releaseViewer = null;
      let rxBuf = Buffer.alloc(0);
      let fragOpcode = 0;
      let fragChunks = [];

      const session = {
        id: sessionId,
        sessionKey: sessionKey || '',
        upstreamPathname: upstreamPathname || '',
        lastSeen: Date.now(),
        /** @type {!Array<{type: number, payload: !Buffer}>} */
        outQueue: [],
        /** @type {?{code: number, reason: string}} */
        closedInfo: null,
        /** @type {?function(boolean=): void} */
        activePollFinish: null,
        sendFrame(opcode, payload) {
          if (session.closedInfo || upstreamSocket.destroyed || !upstreamSocket.writable) {
            return false;
          }
          upstreamSocket.write(encodeWsClientFrame(opcode, payload));
          return true;
        },
        closeFromClient(code, reason) {
          const safeCode =
            typeof code === 'number' &&
            code >= 1000 &&
            code <= 4999 &&
            code !== 1005 &&
            code !== 1006
              ? code
              : 1000;
          const reasonBuf = Buffer.from(String(reason || ''), 'utf-8').subarray(0, 123);
          if (!upstreamSocket.destroyed && upstreamSocket.writable) {
            const closePayload = Buffer.allocUnsafe(2 + reasonBuf.length);
            closePayload.writeUInt16BE(safeCode, 0);
            reasonBuf.copy(closePayload, 2);
            try {
              upstreamSocket.write(encodeWsClientFrame(0x08, closePayload));
              upstreamSocket.end();
            } catch (_) {}
          }
          markClosed(safeCode, reasonBuf.toString('utf-8'));
          const killTimer = setTimeout(() => upstreamSocket.destroy(), 250);
          if (typeof killTimer.unref === 'function') killTimer.unref();
          httpWsSessions.delete(sessionId);
        },
        destroyImmediate() {
          markClosed(1006, '');
          upstreamSocket.destroy();
          httpWsSessions.delete(sessionId);
        },
      };

      const teardown = () => {
        if (tunnelKey && wsTunnels.get(tunnelKey) === teardown) {
          wsTunnels.delete(tunnelKey);
        }
        session.destroyImmediate();
      };

      if (tunnelKey) {
        wsTunnels.set(tunnelKey, teardown);
      }

      function notifyPoll() {
        if (session.activePollFinish) {
          const fn = session.activePollFinish;
          session.activePollFinish = null;
          fn(false);
        }
      }

      function markClosed(code, reason) {
        if (tunnelKey && wsTunnels.get(tunnelKey) === teardown) {
          wsTunnels.delete(tunnelKey);
        }
        if (releaseViewer) {
          const releaseFn = releaseViewer;
          releaseViewer = null;
          releaseFn();
        }
        if (!session.closedInfo) {
          session.closedInfo = { code, reason };
        }
        notifyPoll();
      }

      function enqueueOut(type, payload) {
        if (session.closedInfo) return;
        session.outQueue.push({ type, payload });
        notifyPoll();
      }

      function parseFrames() {
        while (rxBuf.length >= 2) {
          const b0 = rxBuf[0];
          const b1 = rxBuf[1];
          const fin = (b0 & 0x80) !== 0;
          const opcode = b0 & 0x0f;
          const masked = (b1 & 0x80) !== 0;
          let payloadLen = b1 & 0x7f;
          let headerLen = 2;
          if (payloadLen === 126) {
            if (rxBuf.length < 4) return;
            payloadLen = rxBuf.readUInt16BE(2);
            headerLen = 4;
          } else if (payloadLen === 127) {
            if (rxBuf.length < 10) return;
            payloadLen = Number(rxBuf.readBigUInt64BE(2));
            headerLen = 10;
          }
          const maskLen = masked ? 4 : 0;
          if (rxBuf.length < headerLen + maskLen + payloadLen) return;
          const payloadStart = headerLen + maskLen;
          const payloadEnd = payloadStart + payloadLen;
          const framePayload = Buffer.from(rxBuf.subarray(payloadStart, payloadEnd));
          if (masked) {
            const mask = rxBuf.subarray(headerLen, headerLen + 4);
            for (let i = 0; i < payloadLen; i++) {
              framePayload[i] ^= mask[i & 3];
            }
          }
          rxBuf =
            payloadEnd < rxBuf.length
              ? rxBuf.subarray(payloadEnd)
              : Buffer.alloc(0);

          if (opcode === 0x08) {
            let code = 1005;
            let reason = '';
            if (framePayload.length >= 2) {
              code = framePayload.readUInt16BE(0);
              reason = framePayload.subarray(2).toString('utf-8');
            }
            if (!upstreamSocket.destroyed && upstreamSocket.writable) {
              try {
                upstreamSocket.write(encodeWsClientFrame(0x08, framePayload.subarray(0, 2)));
              } catch (_) {}
            }
            markClosed(code, reason);
            upstreamSocket.destroy();
            return;
          } else if (opcode === 0x09) {
            if (!upstreamSocket.destroyed && upstreamSocket.writable) {
              try {
                upstreamSocket.write(encodeWsClientFrame(0x0a, framePayload));
              } catch (_) {}
            }
          } else if (opcode === 0x01 || opcode === 0x02) {
            if (fin) {
              enqueueOut(opcode, framePayload);
            } else {
              fragOpcode = opcode;
              fragChunks = [framePayload];
            }
          } else if (opcode === 0x00 && fragOpcode !== 0) {
            fragChunks.push(framePayload);
            if (fin) {
              enqueueOut(fragOpcode, Buffer.concat(fragChunks));
              fragOpcode = 0;
              fragChunks = [];
            }
          }
        }
      }

      const connectTimer = setTimeout(() => {
        if (!handshakeDone) {
          handshakeDone = true;
          teardown();
          resolve({ ok: false, status: 504 });
        }
      }, 5000);
      if (typeof connectTimer.unref === 'function') connectTimer.unref();

      upstreamSocket.on('connect', () => {
        const wsKey = crypto.randomBytes(16).toString('base64');
        const reqLines = [
          `GET ${cleanPath} HTTP/1.1`,
          `Host: 127.0.0.1:${targetPort}`,
          'Upgrade: websocket',
          'Connection: Upgrade',
          `Sec-WebSocket-Key: ${wsKey}`,
          'Sec-WebSocket-Version: 13',
        ];
        if (protoCheck.list.length > 0) {
          reqLines.push(`Sec-WebSocket-Protocol: ${protoCheck.list.join(', ')}`);
        }
        reqLines.push('', '');
        upstreamSocket.write(reqLines.join('\r\n'));
      });

      upstreamSocket.on('data', (chunk) => {
        rxBuf = rxBuf.length === 0 ? chunk : Buffer.concat([rxBuf, chunk]);
        if (!handshakeDone) {
          const headerEnd = rxBuf.indexOf('\r\n\r\n');
          if (headerEnd === -1) return;
          handshakeDone = true;
          clearTimeout(connectTimer);
          const headerText = rxBuf.subarray(0, headerEnd).toString('latin1');
          rxBuf =
            headerEnd + 4 < rxBuf.length
              ? Buffer.from(rxBuf.subarray(headerEnd + 4))
              : Buffer.alloc(0);
          const lines = headerText.split('\r\n');
          const statusLine = lines[0] || '';
          if (!/^HTTP\/1\.[01]\s+101\b/i.test(statusLine)) {
            teardown();
            resolve({ ok: false, status: 502 });
            return;
          }
          let negotiatedProtocol = '';
          for (let i = 1; i < lines.length; i++) {
            const idx = lines[i].indexOf(':');
            if (idx !== -1) {
              const hk = lines[i].slice(0, idx).trim().toLowerCase();
              if (hk === 'sec-websocket-protocol') {
                negotiatedProtocol = lines[i].slice(idx + 1).trim();
              }
            }
          }
          releaseViewer = addActiveViewer(session.sessionKey);
          httpWsSessions.set(sessionId, session);
          resolve({ ok: true, id: sessionId, protocol: negotiatedProtocol });
          if (rxBuf.length > 0) {
            parseFrames();
          }
          return;
        }
        parseFrames();
      });

      upstreamSocket.on('error', () => {
        clearTimeout(connectTimer);
        if (!handshakeDone) {
          handshakeDone = true;
          teardown();
          resolve({ ok: false, status: 502 });
          return;
        }
        markClosed(1006, '');
      });

      upstreamSocket.on('close', () => {
        clearTimeout(connectTimer);
        if (!handshakeDone) {
          handshakeDone = true;
          teardown();
          resolve({ ok: false, status: 502 });
          return;
        }
        markClosed(1006, '');
      });
    });
  }

  const wsSessionReaperInterval = setInterval(() => {
    const now = Date.now();
    for (const [sid, sess] of httpWsSessions.entries()) {
      if (!sess.activePollFinish && now - sess.lastSeen > 60000) {
        sess.destroyImmediate();
        httpWsSessions.delete(sid);
      }
    }
  }, 5000);
  if (typeof wsSessionReaperInterval.unref === 'function') {
    wsSessionReaperInterval.unref();
  }

  function readControlTokenFromSessionFile(
    sessionKey,
    expectedPid = 0,
    expectedInstanceId = '',
  ) {
    const key = sessionKey || '';
    const matchesIdentity = (parsed) => {
      if (!parsed || typeof parsed !== 'object') return false;
      const pid = Number(parsed.pid || 0);
      if (expectedPid > 0 && pid !== expectedPid) return false;
      const inst = String(parsed.instance_id || '');
      if (expectedInstanceId && inst && inst !== expectedInstanceId) {
        return false;
      }
      return true;
    };
    if (!key) {
      const sessionPaths = options.sessionPaths || getCandidateSessionPaths();
      for (const p of sessionPaths) {
        if (!isSafeOwnedPath(p, false)) continue;
        try {
          const parsed = JSON.parse(fs.readFileSync(p, 'utf-8'));
          if (!matchesIdentity(parsed)) continue;
          const tok = sanitizeControlToken(parsed.control_token);
          if (tok) return tok;
        } catch (_) {}
      }
      return '';
    }
    for (const dir of getCandidateSessionDirs(options)) {
      if (!isSafeOwnedPath(dir, true)) continue;
      let entries;
      try {
        entries = fs.readdirSync(dir);
      } catch (_) {
        continue;
      }
      for (const fname of entries) {
        if (!fname.endsWith('.json') || fname.startsWith('.')) continue;
        const fullPath = path.join(dir, fname);
        if (!isSafeOwnedPath(fullPath, false)) continue;
        const fallbackSid = sanitizeSessionId(fname.slice(0, -'.json'.length));
        try {
          const parsed = JSON.parse(fs.readFileSync(fullPath, 'utf-8'));
          const sid = sanitizeSessionId(parsed.session_id || fallbackSid);
          if (sid !== key || !matchesIdentity(parsed)) continue;
          const tok = sanitizeControlToken(parsed.control_token);
          if (tok) return tok;
        } catch (_) {}
      }
    }
    return '';
  }

  function getSessionControlToken(sessionKey, entry) {
    const key = sessionKey || '';
    const cached = controlTokensBySession.get(key);
    if (cached) return cached;
    const fromDisk = readControlTokenFromSessionFile(
      key,
      entry ? Number(entry.pid || 0) : 0,
      entry ? String(entry.instance_id || '') : '',
    );
    if (fromDisk) {
      controlTokensBySession.set(key, fromDisk);
    }
    return fromDisk;
  }

  function applyCandidateToState(
    target,
    candidate,
    sessionKey = '',
    fromDisk = false,
  ) {
    const key = sessionKey || '';
    if (!candidate || typeof candidate !== 'object') {
      return { changed: false, accepted: false };
    }
    const eventName = String(candidate.event || '');
    const rawPid = Number(candidate.pid || 0);
    const candPid = Number.isInteger(rawPid) && rawPid > 0 ? rawPid : 0;
    if (eventName === 'session_stopped') {
      if (target.pid > 0 && candPid !== target.pid) {
        return { changed: false, accepted: false };
      }
      const hadSession =
        target.http_port > 0 || target.control_port > 0 || target.pid > 0;
      target.http_port = 0;
      target.control_port = 0;
      target.pid = 0;
      target.instance_id = '';
      target.last_active_ms = 0;
      target.max_sessions = null;
      controlTokensBySession.delete(key);
      return { changed: hadSession, accepted: true };
    }
    if (
      eventName !== 'session_started' &&
      target.pid > 0 &&
      candPid !== target.pid
    ) {
      return { changed: false, accepted: false };
    }
    const nextHttpPort = parseValidPort(candidate.http_port);
    const nextControlPort = parseValidPort(candidate.control_port);
    const nextPid = candPid;
    const nextInstanceId = String(candidate.instance_id || '');
    const nextWorkspace = String(candidate.workspace_dir || '');
    const nextWorkspaceName = String(
      candidate.workspace_name ||
        (nextWorkspace ? path.basename(nextWorkspace) : ''),
    );
    const nextRuntimeDir = String(candidate.runtime_dir || '');
    const nextStatusFile = String(candidate.status_file || '');
    const nextSnapshotFile = String(candidate.snapshot_file || '');
    const nextScene = String(candidate.scene_source || '');
    const wasInactiveOrReplaced =
      target.http_port <= 0 ||
      (nextPid > 0 && target.pid > 0 && nextPid !== target.pid) ||
      (Boolean(nextInstanceId) &&
        Boolean(target.instance_id) &&
        nextInstanceId !== target.instance_id);
    const changed =
      (nextHttpPort > 0 && nextHttpPort !== target.http_port) ||
      (nextControlPort > 0 && nextControlPort !== target.control_port) ||
      (nextPid > 0 && nextPid !== target.pid) ||
      (Boolean(nextInstanceId) && nextInstanceId !== target.instance_id) ||
      (nextWorkspace && nextWorkspace !== target.workspace_dir);

    if (nextHttpPort > 0) target.http_port = nextHttpPort;
    if (nextControlPort > 0) target.control_port = nextControlPort;
    if (nextPid > 0) target.pid = nextPid;
    if (nextInstanceId) {
      target.instance_id = nextInstanceId;
    } else if (wasInactiveOrReplaced) {
      target.instance_id = '';
    }
    if (nextWorkspace) target.workspace_dir = nextWorkspace;
    if (nextWorkspaceName) target.workspace_name = nextWorkspaceName;
    if (nextRuntimeDir) target.runtime_dir = nextRuntimeDir;
    if (nextStatusFile) target.status_file = nextStatusFile;
    if (nextSnapshotFile) target.snapshot_file = nextSnapshotFile;
    if (nextScene) target.scene_source = nextScene;
    if (candidate.started_at) target.started_at = Number(candidate.started_at);
    if (
      candidate.max_sessions !== undefined &&
      candidate.max_sessions !== null
    ) {
      const rawMax = Number(candidate.max_sessions);
      if (Number.isInteger(rawMax) && rawMax >= 0) {
        target.max_sessions = rawMax;
      }
    } else if (wasInactiveOrReplaced) {
      target.max_sessions = null;
    }
    if (wasInactiveOrReplaced) {
      controlTokensBySession.delete(key);
    }
    if (fromDisk) {
      const nextControlToken = sanitizeControlToken(candidate.control_token);
      if (nextControlToken) {
        controlTokensBySession.set(key, nextControlToken);
      } else {
        controlTokensBySession.delete(key);
      }
    }
    if (target.http_port > 0) {
      if (!fromDisk) {
        target.last_active_ms = nextActivityTick();
      } else if (wasInactiveOrReplaced || !(target.last_active_ms > 0)) {
        target.last_active_ms =
          normalizeStartedAtMs(candidate.started_at) || nextActivityTick();
      }
    }
    return { changed, accepted: true };
  }

  function updateSessionState(candidate, { fromDisk = false } = {}) {
    if (!candidate || typeof candidate !== 'object') {
      return { sessionId: '', state, changed: false, accepted: false };
    }
    const sid = sanitizeSessionId(candidate.session_id || '');
    if (sid) {
      let target = sessions.get(sid);
      if (!target) {
        if (candidate.event === 'session_stopped') {
          return {
            sessionId: sid,
            state: createEmptySessionState(sid),
            changed: false,
            accepted: false,
          };
        }
        target = createEmptySessionState(sid);
        sessions.set(sid, target);
      }
      const { changed, accepted } = applyCandidateToState(
        target,
        candidate,
        sid,
        fromDisk,
      );
      return { sessionId: sid, state: target, changed, accepted };
    }
    const { changed, accepted } = applyCandidateToState(
      state,
      candidate,
      '',
      fromDisk,
    );
    return { sessionId: '', state, changed, accepted };
  }

  function resolveSession(reqSession) {
    const { sessionKey, explicit } = reqSession || {
      sessionKey: '',
      explicit: false,
    };
    if (explicit) {
      if (!sessionKey) {
        const hasLegacy =
          state.http_port > 0 ||
          Boolean(state.snapshot_file) ||
          Boolean(state.runtime_dir);
        return { state: hasLegacy ? state : null, resolvedKey: '' };
      }
      return {
        state: sessions.get(sessionKey) || null,
        resolvedKey: sessionKey,
      };
    }
    if (sessionKey) {
      const exact = sessions.get(sessionKey);
      if (exact && exact.http_port > 0) {
        return { state: exact, resolvedKey: sessionKey };
      }
      if (state.http_port > 0) {
        return { state, resolvedKey: '' };
      }
      if (exact) {
        return { state: exact, resolvedKey: sessionKey };
      }
      return { state: null, resolvedKey: sessionKey };
    }
    return { state, resolvedKey: '' };
  }

  function listActiveSessions() {
    const out = [];
    const pickPublicFields = (entry, sessionId) => ({
      session_id: sessionId,
      workspace_name: entry.workspace_name || '',
      workspace_dir: entry.workspace_dir || '',
      scene_source: entry.scene_source || '',
      http_port: entry.http_port,
      started_at: entry.started_at || 0,
    });
    for (const [sid, entry] of sessions.entries()) {
      if (entry.http_port > 0) {
        out.push(pickPublicFields(entry, sid));
      }
    }
    if (state.http_port > 0) {
      out.push(pickPublicFields(state, 'default'));
    }
    out.sort((a, b) => Number(b.started_at || 0) - Number(a.started_at || 0));
    return out;
  }

  function postControlShutdown(
    controlPort,
    payload,
    timeoutMs = 400,
    controlToken = '',
  ) {
    return new Promise((resolve) => {
      const rawBody = Buffer.from(JSON.stringify(payload), 'utf-8');
      const headers = {
        'Content-Type': 'application/json',
        'Content-Length': String(rawBody.length),
      };
      const safeToken = sanitizeControlToken(controlToken);
      if (safeToken) {
        headers['X-Studio-Control-Token'] = safeToken;
      }
      let settled = false;
      const done = (result) => {
        if (settled) return;
        settled = true;
        resolve(result);
      };
      const req = http.request(
        {
          hostname: '127.0.0.1',
          port: controlPort,
          method: 'POST',
          path: '/_studio/shutdown',
          headers,
        },
        (res) => {
          const chunks = [];
          let totalBytes = 0;
          let overflowed = false;
          res.on('data', (c) => {
            if (overflowed) return;
            const buf = Buffer.isBuffer(c) ? c : Buffer.from(c);
            totalBytes += buf.length;
            if (totalBytes > MAX_CONTROL_RESPONSE_BYTES) {
              overflowed = true;
              chunks.length = 0;
              return;
            }
            chunks.push(buf);
          });
          res.on('end', () => {
            let parsed = {};
            if (!overflowed) {
              try {
                parsed = JSON.parse(
                  Buffer.concat(chunks, totalBytes).toString('utf-8'),
                );
              } catch (_) {}
            }
            done({ status: res.statusCode || 0, body: parsed, netError: false });
          });
        },
      );
      req.setTimeout(timeoutMs, () => {
        req.destroy();
        done({ status: 0, body: {}, netError: true });
      });
      req.on('error', () => done({ status: 0, body: {}, netError: true }));
      req.write(rawBody);
      req.end();
    });
  }

  async function shutdownSessionVictim(sid, entry) {
    if (
      !(entry.http_port > 0) ||
      entry.max_sessions === 0 ||
      hasActiveViewers(sid)
    ) {
      return false;
    }
    const targetPid = entry.pid;
    const targetHttpPort = entry.http_port;
    const targetControlPort = entry.control_port;
    const targetInstanceId = entry.instance_id || '';
    const targetStartedAt = Number(entry.started_at || 0);
    const evictKey = `${sid}:${targetPid}:${targetControlPort}`;
    if (evictingKeys.has(evictKey)) return false;
    evictingKeys.add(evictKey);
    try {
      let shouldEvict = true;
      if (targetControlPort > 0) {
        const payload = {
          pid: targetPid,
          session_id: sid,
          only_if_idle: true,
          reason: 'LRU session cap exceeded',
        };
        if (targetInstanceId) {
          payload.instance_id = targetInstanceId;
        }
        const targetControlToken = getSessionControlToken(sid, entry);
        const resp = await postControlShutdown(
          targetControlPort,
          payload,
          400,
          targetControlToken,
        );
        if (resp.status === 409) {
          shouldEvict = false;
          if (resp.body && Number(resp.body.active_viewers || 0) > 0) {
            touchSession(sid);
          }
        } else if (!resp.netError && (resp.status < 200 || resp.status >= 300)) {
          shouldEvict = false;
        }
      }
      if (
        shouldEvict &&
        sessions.get(sid) === entry &&
        entry.pid === targetPid &&
        entry.http_port === targetHttpPort
      ) {
        evictedDiskSnapshots.set(sid, {
          pid: targetPid,
          started_at: targetStartedAt,
          instance_id: targetInstanceId,
        });
        diskBackedSessionPids.delete(sid);
        controlTokensBySession.delete(sid);
        entry.http_port = 0;
        entry.control_port = 0;
        entry.pid = 0;
        entry.instance_id = '';
        entry.last_active_ms = 0;
        entry.max_sessions = null;
        broadcastSse(
          { event: 'session_stopped', session_id: sid, reason: 'lru_evicted' },
          sid,
        );
        return true;
      }
      return false;
    } finally {
      evictingKeys.delete(evictKey);
    }
  }

  function remainingSessionExcess() {
    if (!(maxSessions > 0)) return 0;
    let liveCount = 0;
    let inFlightCount = 0;
    for (const [sid, entry] of sessions.entries()) {
      if (entry.http_port > 0) {
        liveCount += 1;
        if (evictingKeys.has(`${sid}:${entry.pid}:${entry.control_port}`)) {
          inFlightCount += 1;
        }
      }
    }
    return liveCount - inFlightCount - maxSessions;
  }

  async function enforceMaxSessions(protectedKeys = '') {
    if (remainingSessionExcess() <= 0) return;
    const protectedSet =
      protectedKeys instanceof Set
        ? protectedKeys
        : protectedKeys
          ? new Set([protectedKeys])
          : new Set();
    const candidates = [];
    for (const [sid, entry] of sessions.entries()) {
      if (!(entry.http_port > 0)) continue;
      if (protectedSet.has(sid)) continue;
      if (entry.max_sessions === 0) continue;
      if (hasActiveViewers(sid)) continue;
      if (evictingKeys.has(`${sid}:${entry.pid}:${entry.control_port}`)) {
        continue;
      }
      candidates.push([sid, entry]);
    }
    candidates.sort((a, b) => {
      const diff = (a[1].last_active_ms || 0) - (b[1].last_active_ms || 0);
      if (diff !== 0) return diff;
      const sDiff = Number(a[1].started_at || 0) - Number(b[1].started_at || 0);
      if (sDiff !== 0) return sDiff;
      return a[0].localeCompare(b[0]);
    });
    for (const [sid, entry] of candidates) {
      if (remainingSessionExcess() <= 0) break;
      if (!(entry.http_port > 0)) continue;
      await shutdownSessionVictim(sid, entry);
    }
  }

  function refreshFromSessionFiles() {
    const sessionPaths = options.sessionPaths || getCandidateSessionPaths();
    let newest = null;
    let newestMtime = -1;
    let hadLegacyTransientError = false;
    const deadLegacyPids = new Set();
    for (const p of sessionPaths) {
      if (!fs.existsSync(p)) continue;
      if (!isSafeOwnedPath(p, false)) continue;
      try {
        const stat = fs.statSync(p);
        const parsed = JSON.parse(fs.readFileSync(p, 'utf-8'));
        const httpPort = parseValidPort(parsed.http_port);
        if (!(httpPort > 0)) continue;
        const pid = Number(parsed.pid || 0);
        if (checkPidLiveness && pid > 0 && !isPidAlive(pid)) {
          deadLegacyPids.add(pid);
          continue;
        }
        const ts = Number(parsed.started_at || stat.mtimeMs || 0);
        if (ts >= newestMtime) {
          newestMtime = ts;
          newest = parsed;
        }
      } catch (_) {
        hadLegacyTransientError = true;
      }
    }
    if (newest) {
      diskBackedLegacyPid = Number(newest.pid || 0);
      const { changed } = updateSessionState(
        {
          ...newest,
          event: 'session_started',
          session_id: '',
        },
        { fromDisk: true },
      );
      if (changed) {
        broadcastSse({ event: 'session_started', ...state }, '');
      }
    } else if (!hadLegacyTransientError) {
      const diskEvict =
        diskBackedLegacyPid !== null && state.pid === diskBackedLegacyPid;
      const deadPidEvict = state.pid > 0 && deadLegacyPids.has(state.pid);
      if (diskEvict || deadPidEvict) {
        diskBackedLegacyPid = null;
        controlTokensBySession.delete('');
        if (state.http_port > 0 || state.control_port > 0 || state.pid > 0) {
          state.http_port = 0;
          state.control_port = 0;
          state.pid = 0;
          broadcastSse({ event: 'session_stopped', session_id: '' }, '');
        }
      }
    }

    const sessionDirs = getCandidateSessionDirs(options);
    const newestBySid = new Map();
    const seenOnDiskSids = new Set();
    const transientErrorSids = new Set();
    const deadNamedPids = new Map();
    for (const dir of sessionDirs) {
      if (!fs.existsSync(dir)) continue;
      if (!isSafeOwnedPath(dir, true)) continue;
      let entries;
      try {
        entries = fs.readdirSync(dir);
      } catch (_) {
        continue;
      }
      for (const fname of entries) {
        if (!fname.endsWith('.json') || fname.startsWith('.')) continue;
        const fullPath = path.join(dir, fname);
        if (!isSafeOwnedPath(fullPath, false)) continue;
        const fallbackSid = sanitizeSessionId(
          fname.slice(0, -'.json'.length),
        );
        try {
          const stat = fs.statSync(fullPath);
          const parsed = JSON.parse(fs.readFileSync(fullPath, 'utf-8'));
          const httpPort = parseValidPort(parsed.http_port);
          if (!(httpPort > 0)) continue;
          const sid = sanitizeSessionId(parsed.session_id || fallbackSid);
          if (!sid) continue;
          seenOnDiskSids.add(sid);
          const pid = Number(parsed.pid || 0);
          if (checkPidLiveness && pid > 0 && !isPidAlive(pid)) {
            let deadSet = deadNamedPids.get(sid);
            if (!deadSet) {
              deadSet = new Set();
              deadNamedPids.set(sid, deadSet);
            }
            deadSet.add(pid);
            continue;
          }
          const evictedSnap = evictedDiskSnapshots.get(sid);
          if (evictedSnap) {
            const candInst = String(parsed.instance_id || '');
            const candStarted = Number(parsed.started_at || 0);
            const sameInstance =
              candInst && evictedSnap.instance_id
                ? candInst === evictedSnap.instance_id
                : pid === evictedSnap.pid &&
                  candStarted === evictedSnap.started_at;
            if (sameInstance) {
              continue;
            }
            evictedDiskSnapshots.delete(sid);
          }
          const ts = Number(parsed.started_at || stat.mtimeMs || 0);
          const prev = newestBySid.get(sid);
          if (!prev || ts >= prev.ts) {
            newestBySid.set(sid, {
              ts,
              parsed: {
                ...parsed,
                event: 'session_started',
                session_id: sid,
              },
            });
          }
        } catch (_) {
          if (fallbackSid) transientErrorSids.add(fallbackSid);
        }
      }
    }

    for (const sid of Array.from(evictedDiskSnapshots.keys())) {
      if (!seenOnDiskSids.has(sid) && !transientErrorSids.has(sid)) {
        evictedDiskSnapshots.delete(sid);
      }
    }

    const newlyDiscoveredDiskItems = [];
    for (const [sid, item] of newestBySid.entries()) {
      diskBackedSessionPids.set(sid, Number(item.parsed.pid || 0));
      const { state: target, changed } = updateSessionState(item.parsed, {
        fromDisk: true,
      });
      if (changed) {
        newlyDiscoveredDiskItems.push({ sid, ts: item.ts });
        broadcastSse({ event: 'session_started', ...target }, sid);
      }
    }

    for (const [sid, diskPid] of Array.from(diskBackedSessionPids.entries())) {
      if (newestBySid.has(sid) || transientErrorSids.has(sid)) {
        continue;
      }
      diskBackedSessionPids.delete(sid);
      const entry = sessions.get(sid);
      if (
        entry &&
        entry.pid === diskPid &&
        (entry.http_port > 0 || entry.control_port > 0 || entry.pid > 0)
      ) {
        controlTokensBySession.delete(sid);
        entry.http_port = 0;
        entry.control_port = 0;
        entry.pid = 0;
        entry.instance_id = '';
        entry.last_active_ms = 0;
        entry.max_sessions = null;
        broadcastSse({ event: 'session_stopped', session_id: sid }, sid);
      }
    }

    for (const [sid, deadPids] of deadNamedPids.entries()) {
      if (newestBySid.has(sid) || transientErrorSids.has(sid)) {
        continue;
      }
      const entry = sessions.get(sid);
      if (
        entry &&
        entry.pid > 0 &&
        deadPids.has(entry.pid) &&
        (entry.http_port > 0 || entry.control_port > 0)
      ) {
        diskBackedSessionPids.delete(sid);
        controlTokensBySession.delete(sid);
        entry.http_port = 0;
        entry.control_port = 0;
        entry.pid = 0;
        entry.instance_id = '';
        entry.last_active_ms = 0;
        entry.max_sessions = null;
        broadcastSse({ event: 'session_stopped', session_id: sid }, sid);
      }
    }

    if (newlyDiscoveredDiskItems.length > 0 && maxSessions > 0) {
      newlyDiscoveredDiskItems.sort((a, b) => b.ts - a.ts);
      const protectedSet = new Set(
        newlyDiscoveredDiskItems.slice(0, maxSessions).map((item) => item.sid),
      );
      void enforceMaxSessions(protectedSet);
    }
  }

  const UI_ACTIVITY_POLL_WINDOW_MS = 15000;
  let lastUiActivityMs = 0;

  function markUiActivity() {
    lastUiActivityMs = Date.now();
  }

  refreshFromSessionFiles();
  const pollInterval = setInterval(() => {
    // Gate background session-file polling on an active pane connection or
    // recent UI request so a closed AuxPane does zero periodic filesystem polling.
    if (
      sseClients.size === 0 &&
      Date.now() - lastUiActivityMs > UI_ACTIVITY_POLL_WINDOW_MS
    ) {
      return;
    }
    refreshFromSessionFiles();
  }, 1000);
  if (typeof pollInterval.unref === 'function') {
    pollInterval.unref();
  }

  function serveStandbyHtml(req, res) {
    let html = '<html><body><h1>MuJoCo Studio Standby</h1></body></html>';
    const candidatePaths = [STANDBY_HTML_PATH];
    if (process.argv[1]) {
      candidatePaths.unshift(
        path.join(path.dirname(path.resolve(process.argv[1])), 'standby.html'),
      );
    }
    if (options && options.standbyHtmlPath) {
      candidatePaths.unshift(options.standbyHtmlPath);
    }
    for (const p of candidatePaths) {
      try {
        if (fs.existsSync(p)) {
          html = fs.readFileSync(p, 'utf-8');
          break;
        }
      } catch (_) {}
    }
    const reqToken = extractRequestToken(req);
    if (reqToken) {
      const qs = `?token=${encodeURIComponent(reqToken)}`;
      html = html.replace(/src="\/preload\.js"/g, `src="/preload.js${qs}"`);
    }
    const buf = Buffer.from(html, 'utf-8');
    res.writeHead(200, {
      'Content-Type': 'text/html; charset=utf-8',
      'Content-Length': String(buf.length),
      'Cache-Control': 'no-store',
    });
    res.end(buf);
  }

  function proxyHttpToPort(req, res, targetPort, targetPath, proxyOptions = false) {
    const transformHtml =
      typeof proxyOptions === 'boolean'
        ? proxyOptions
        : Boolean(proxyOptions && proxyOptions.transformHtml);
    const loopbackControl = Boolean(
      proxyOptions &&
        typeof proxyOptions === 'object' &&
        proxyOptions.loopbackControl,
    );
    const controlToken =
      proxyOptions && typeof proxyOptions === 'object'
        ? sanitizeControlToken(proxyOptions.controlToken)
        : '';
    const onError =
      proxyOptions && typeof proxyOptions === 'object' ? proxyOptions.onError : null;
    const reqSession =
      proxyOptions && typeof proxyOptions === 'object' && proxyOptions.reqSession
        ? proxyOptions.reqSession
        : extractRequestSession(req);

    // Keep the browser's `Host` on WebViewer (`http_port`) requests: a viewer
    // may check it against front-end proxy headers and reject rewritten `Host`
    // values (421). Strip `Origin` and rewrite `Host` to loopback only when
    // proxying authenticated requests to `studiod`'s loopback `control_port`.
    const outHeaders = { ...req.headers };
    delete outHeaders['accept-encoding'];
    if (loopbackControl) {
      delete outHeaders['origin'];
      delete outHeaders['x-studio-control-token'];
      outHeaders['host'] = `127.0.0.1:${targetPort}`;
      if (controlToken) {
        outHeaders['x-studio-control-token'] = controlToken;
      }
    }

    const reqToken = extractRequestToken(req);

    const proxyReq = http.request(
      {
        hostname: '127.0.0.1',
        port: targetPort,
        method: req.method,
        path: targetPath,
        headers: outHeaders,
      },
      (proxyRes) => {
        const cleanHeaders = {};
        for (const [k, v] of Object.entries(proxyRes.headers)) {
          if (!STRIPPED_RESPONSE_HEADERS.has(k.toLowerCase()) && v !== undefined) {
            cleanHeaders[k] = v;
          }
        }

        if (
          transformHtml &&
          proxyRes.statusCode === 200 &&
          String(proxyRes.headers['content-type'] || '').includes('text/html')
        ) {
          const chunks = [];
          let htmlBytes = 0;
          let htmlOverflow = false;
          proxyRes.on('data', (c) => {
            if (htmlOverflow) return;
            const buf = Buffer.isBuffer(c) ? c : Buffer.from(c);
            htmlBytes += buf.length;
            if (htmlBytes > maxHtmlProxyBytes) {
              htmlOverflow = true;
              chunks.length = 0;
              proxyRes.destroy();
              if (!res.headersSent) {
                sendJson(res, 502, {
                  error: 'Upstream HTML response exceeds size limit',
                });
              }
              return;
            }
            chunks.push(buf);
          });
          proxyRes.on('end', () => {
            if (htmlOverflow || res.headersSent) return;
            const rawHtml = Buffer.concat(chunks, htmlBytes).toString('utf-8');
            const injected = injectClientBridgeIntoHtml(
              rawHtml,
              reqToken,
              reqSession.sessionKey,
              reqSession.explicit,
            );
            const buf = Buffer.from(injected, 'utf-8');
            cleanHeaders['content-length'] = String(buf.length);
            cleanHeaders['cache-control'] = 'no-store';
            res.writeHead(proxyRes.statusCode || 200, cleanHeaders);
            res.end(buf);
          });
          return;
        }

        if (proxyRes.headers['content-length'] !== undefined) {
          cleanHeaders['content-length'] = proxyRes.headers['content-length'];
        }
        res.writeHead(proxyRes.statusCode || 200, cleanHeaders);
        proxyRes.pipe(res);
      },
    );

    proxyReq.on('error', () => {
      req.resume();
      if (typeof onError === 'function' && !res.headersSent) {
        onError();
      } else if (transformHtml && !res.headersSent) {
        serveStandbyHtml(req, res);
      } else if (!res.headersSent) {
        sendJson(res, 502, {
          error: 'MuJoCo Studio daemon is not reachable',
          http_port: targetPort,
        });
      } else {
        res.end();
      }
    });

    req.pipe(proxyReq);
  }

  function serveContextFallbackOr503(req, res, pathname, targetState) {
    const fallbackState = targetState || createEmptySessionState('');
    // Fallback for GET /_studio/context: read snapshot_file from out-of-workspace runtime_dir.
    if (req.method === 'GET' && pathname === '/_studio/context') {
      const candidateFiles = [];
      if (fallbackState.snapshot_file) {
        candidateFiles.push(fallbackState.snapshot_file);
      } else if (fallbackState.runtime_dir) {
        candidateFiles.push(
          path.join(fallbackState.runtime_dir, 'latest_snapshot.json'),
        );
      }
      const allowedRoots = getExpectedRuntimeRoots(options);
      for (const snapPath of candidateFiles) {
        const snap = readSafeSnapshotJson(
          snapPath,
          allowedRoots,
          maxSnapshotBytes,
        );
        if (snap !== null) {
          sendJson(res, 200, snap);
          return;
        }
      }
    }
    sendJson(res, 503, {
      error: 'Simulation control server is not running',
      ...fallbackState,
    });
  }

  async function handleCustomStudioRoutes(req, res, pathname, cleanUrl) {
    if (req.method === 'GET' && pathname === '/_studio/ws/prime') {
      res.writeHead(204, { 'Cache-Control': 'no-store' });
      res.end();
      return true;
    }

    if (req.method === 'GET' && pathname === '/_studio/sessions') {
      refreshFromSessionFiles();
      const reqSession = extractRequestSession(req);
      const resolved = resolveSession(reqSession);
      sendJson(res, 200, {
        requested_session: reqSession.sessionKey,
        explicit: reqSession.explicit,
        resolved_session: resolved.resolvedKey,
        sessions: listActiveSessions(),
      });
      return true;
    }

    if (req.method === 'POST' && pathname === '/_studio/ws/open') {
      const body = await readJsonBody(req, maxJsonBodyBytes);
      const protoCheck = validateWsProtocols(body.protocols);
      if (!protoCheck.ok) {
        sendJson(res, 400, { error: 'Invalid WebSocket subprotocol' });
        return true;
      }
      refreshFromSessionFiles();
      const reqSession = extractRequestSession(req, body);
      const resolved = resolveSession(reqSession);
      const targetPort = resolved.state ? resolved.state.http_port : 0;
      if (!targetPort || targetPort <= 0) {
        sendJson(res, 503, { error: 'No active MuJoCo Studio session' });
        return true;
      }
      const cleanTarget = stripSidecarAuthParams(String(body.target || '/'));
      let parsedTarget;
      try {
        parsedTarget = new URL(cleanTarget, 'http://127.0.0.1');
      } catch (_) {
        sendJson(res, 400, { error: 'Invalid WebSocket target path' });
        return true;
      }
      if (
        parsedTarget.pathname !== '/ui' &&
        parsedTarget.pathname !== '/state' &&
        parsedTarget.pathname !== '/drop'
      ) {
        sendJson(res, 400, { error: 'Unsupported WebSocket path' });
        return true;
      }
      const upstreamPath = (parsedTarget.pathname || '/') + (parsedTarget.search || '');
      if (!isSafeHttpRequestTarget(upstreamPath)) {
        sendJson(res, 400, { error: 'Invalid WebSocket target path' });
        return true;
      }
      const result = await openUpstreamWsSession(
        targetPort,
        upstreamPath,
        protoCheck.list,
        resolved.resolvedKey,
        parsedTarget.pathname,
      );
      if (!result.ok) {
        sendJson(res, result.status || 502, {
          error: 'Upstream WebSocket handshake failed',
        });
        return true;
      }
      sendJson(res, 200, { id: result.id, protocol: result.protocol || '' });
      return true;
    }

    if (req.method === 'POST' && pathname === '/_studio/ws/send') {
      const parsedReqUrl = new URL(cleanUrl, 'http://127.0.0.1');
      const sid = parsedReqUrl.searchParams.get('id') || '';
      const session = httpWsSessions.get(sid);
      const sendLimit =
        session && session.upstreamPathname === '/drop'
          ? maxWsDropBodyBytes
          : maxWsSendBodyBytes;
      const raw = await readRawBody(req, sendLimit);
      if (!session || session.closedInfo) {
        res.writeHead(410, { 'Cache-Control': 'no-store' });
        res.end();
        return true;
      }
      session.lastSeen = Date.now();
      touchSession(session.sessionKey);
      let off = 0;
      while (off + 5 <= raw.length) {
        const opcode = raw[off] === 0x01 ? 0x01 : 0x02;
        const len = raw.readUInt32BE(off + 1);
        if (off + 5 + len > raw.length) break;
        const payload = raw.subarray(off + 5, off + 5 + len);
        off += 5 + len;
        if (!session.sendFrame(opcode, payload)) {
          res.writeHead(410, { 'Cache-Control': 'no-store' });
          res.end();
          return true;
        }
      }
      res.writeHead(204, { 'Cache-Control': 'no-store' });
      res.end();
      return true;
    }

    if (req.method === 'POST' && pathname === '/_studio/ws/poll') {
      const parsedReqUrl = new URL(cleanUrl, 'http://127.0.0.1');
      const sid = parsedReqUrl.searchParams.get('id') || '';
      const session = httpWsSessions.get(sid);
      await readRawBody(req, maxWsPollBodyBytes);
      if (!session) {
        res.writeHead(410, { 'Cache-Control': 'no-store' });
        res.end();
        return true;
      }
      session.lastSeen = Date.now();
      touchSession(session.sessionKey);
      if (session.activePollFinish) {
        const prevFinish = session.activePollFinish;
        session.activePollFinish = null;
        prevFinish(true);
      }

      const MAX_POLL_BATCH_BYTES = 16 * 1024 * 1024;
      const sendPollResponse = (forceEmpty) => {
        if (res.writableEnded || res.destroyed) return;
        if (forceEmpty) {
          res.writeHead(200, {
            'Content-Type': 'application/octet-stream',
            'Content-Length': '0',
            'Cache-Control': 'no-store',
          });
          res.end();
          return;
        }
        const records = [];
        let totalBytes = 0;
        while (session.outQueue.length > 0) {
          const next = session.outQueue[0];
          const recBytes = 5 + next.payload.length;
          if (records.length > 0 && totalBytes + recBytes > MAX_POLL_BATCH_BYTES) {
            break;
          }
          session.outQueue.shift();
          records.push(next);
          totalBytes += recBytes;
        }
        if (session.outQueue.length === 0 && session.closedInfo !== null) {
          const reasonBuf = Buffer.from(session.closedInfo.reason || '', 'utf-8');
          const closePayload = Buffer.allocUnsafe(2 + reasonBuf.length);
          closePayload.writeUInt16BE(session.closedInfo.code || 1005, 0);
          reasonBuf.copy(closePayload, 2);
          records.push({ type: 0x08, payload: closePayload });
          totalBytes += 5 + closePayload.length;
          httpWsSessions.delete(sid);
        }
        if (totalBytes === 0) {
          res.writeHead(200, {
            'Content-Type': 'application/octet-stream',
            'Content-Length': '0',
            'Cache-Control': 'no-store',
          });
          res.end();
          return;
        }
        const out = Buffer.allocUnsafe(totalBytes);
        let offset = 0;
        for (let i = 0; i < records.length; i++) {
          const rec = records[i];
          out[offset] = rec.type;
          out.writeUInt32BE(rec.payload.length, offset + 1);
          rec.payload.copy(out, offset + 5);
          offset += 5 + rec.payload.length;
        }
        res.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(out.length),
          'Cache-Control': 'no-store',
        });
        res.end(out);
      };

      if (session.outQueue.length > 0 || session.closedInfo !== null) {
        sendPollResponse(false);
        return true;
      }

      let finished = false;
      const finish = (forceEmpty = false) => {
        if (finished) return;
        finished = true;
        clearTimeout(waitTimer);
        if (session.activePollFinish === finish) {
          session.activePollFinish = null;
        }
        session.lastSeen = Date.now();
        sendPollResponse(Boolean(forceEmpty));
      };
      const waitTimer = setTimeout(() => finish(false), 1500);
      if (typeof waitTimer.unref === 'function') waitTimer.unref();
      session.activePollFinish = finish;
      req.on('close', () => {
        if (!finished) {
          finished = true;
          clearTimeout(waitTimer);
          if (session.activePollFinish === finish) {
            session.activePollFinish = null;
          }
        }
      });
      return true;
    }

    if (req.method === 'POST' && pathname === '/_studio/ws/close') {
      const parsedReqUrl = new URL(cleanUrl, 'http://127.0.0.1');
      const sid = parsedReqUrl.searchParams.get('id') || '';
      const body = await readJsonBody(req, maxJsonBodyBytes);
      const session = httpWsSessions.get(sid);
      if (session) {
        session.closeFromClient(body.code, body.reason);
      }
      res.writeHead(204, { 'Cache-Control': 'no-store' });
      res.end();
      return true;
    }

    if (req.method === 'GET' && pathname === '/_studio/events') {
      refreshFromSessionFiles();
      const reqSession = extractRequestSession(req);
      const resolved = resolveSession(reqSession);
      const targetState =
        resolved.state || createEmptySessionState(reqSession.sessionKey);
      const parsedEventsUrl = new URL(cleanUrl, 'http://127.0.0.1');
      if (parsedEventsUrl.searchParams.get('poll') === '1') {
        const sinceParam = parsedEventsUrl.searchParams.get('since');
        const since = sinceParam !== null ? Number(sinceParam) : eventSeq;
        const history = eventHistoryBySession.get(resolved.resolvedKey || '') || [];
        const events = Number.isFinite(since)
          ? history
              .filter((item) => item.seq > since)
              .map((item) => item.payload)
          : [];
        sendJson(res, 200, { seq: eventSeq, state: targetState, events });
        return true;
      }
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache, no-transform',
        'Connection': 'keep-alive',
      });
      res.write(
        `data: ${JSON.stringify({ event: 'connected', ...targetState })}\n\n`,
      );
      const client = {
        res,
        requestedKey: reqSession.sessionKey,
        explicit: reqSession.explicit,
      };
      sseClients.add(client);
      req.on('close', () => sseClients.delete(client));
      return true;
    }

    if (req.method === 'POST' && pathname === '/_studio/notify') {
      const body = await readJsonBody(req, maxJsonBodyBytes);
      if (body && body.event === 'session_started') {
        const startedSid = sanitizeSessionId(body.session_id || '');
        if (startedSid) {
          evictedDiskSnapshots.delete(startedSid);
        }
      }
      const updated = updateSessionState(body);
      if (updated.accepted) {
        const isLifecycleEvent =
          body.event === 'session_started' || body.event === 'session_stopped';
        if (isLifecycleEvent || updated.changed) {
          if (updated.sessionId) {
            diskBackedSessionPids.delete(updated.sessionId);
          } else {
            diskBackedLegacyPid = null;
          }
        }
        const { control_token: _ignoredControlToken, ...safeBody } = body;
        void _ignoredControlToken;
        broadcastSse(
          {
            ...safeBody,
            ...updated.state,
            event: body.event || 'notify',
            session_id: updated.sessionId,
          },
          updated.sessionId,
        );
        if (body.event === 'session_started' && updated.sessionId) {
          await enforceMaxSessions(updated.sessionId);
        }
      }
      sendJson(res, 200, {
        ok: true,
        ignored: !updated.accepted,
        session_id: updated.sessionId,
        state: updated.state,
      });
      return true;
    }

    if (req.method === 'GET' && pathname === '/_studio/status') {
      refreshFromSessionFiles();
      const reqSession = extractRequestSession(req);
      const resolved = resolveSession(reqSession);
      const parsedStatusUrl = new URL(cleanUrl, 'http://127.0.0.1');
      const isProbe =
        parsedStatusUrl.searchParams.get('probe') === '1' ||
        parsedStatusUrl.searchParams.get('probe') === 'true';
      if (!isProbe && resolved.state && resolved.state.http_port > 0) {
        touchSession(resolved.resolvedKey);
      }
      const targetState =
        resolved.state || createEmptySessionState(reqSession.sessionKey);
      if (targetState.control_port > 0) {
        const upstreamStatusPath = isProbe
          ? '/_studio/status?probe=1'
          : '/_studio/status';
        proxyHttpToPort(req, res, targetState.control_port, upstreamStatusPath, {
          reqSession,
          loopbackControl: true,
          controlToken: getSessionControlToken(resolved.resolvedKey, targetState),
          onError: () =>
            sendJson(res, 200, {
              ok: false,
              daemon_connected: false,
              ...targetState,
            }),
        });
        return true;
      }
      sendJson(res, 200, {
        ok: false,
        daemon_connected: false,
        ...targetState,
      });
      return true;
    }

    if (
      pathname === '/_studio/context' ||
      pathname === '/_studio/context/capture' ||
      pathname === '/_studio/reload'
    ) {
      refreshFromSessionFiles();
      const reqSession = extractRequestSession(req);
      const resolved = resolveSession(reqSession);
      if (resolved.state && resolved.state.http_port > 0) {
        touchSession(resolved.resolvedKey);
      }
      const targetState =
        resolved.state || createEmptySessionState(reqSession.sessionKey);
      if (targetState.control_port > 0) {
        proxyHttpToPort(req, res, targetState.control_port, cleanUrl, {
          reqSession,
          loopbackControl: true,
          controlToken: getSessionControlToken(resolved.resolvedKey, targetState),
          onError: () =>
            serveContextFallbackOr503(req, res, pathname, targetState),
        });
        return true;
      }
      serveContextFallbackOr503(req, res, pathname, targetState);
      return true;
    }

    return false;
  }

  // Try loading SidecarApp from sidecar_sdk when injected by the host IDE.
  let server = null;
  let sdkHandler = null;

  if (!options.disableSdk) {
    try {
      const sdk = await import('sidecar_sdk');
      const app = new sdk.SidecarApp();
      app.page('/', () => sdk.Response.html('<html></html>'));
      server = await app.run();
      const listeners = server.listeners('request');
      if (listeners.length > 0) {
        sdkHandler = listeners[0];
        server.removeAllListeners('request');
      }
    } catch (_) {
      server = null;
    }
  }

  if (!server) {
    const requestedPort =
      Number(
        options.port ??
          process.env.ANTIGRAVITY_SIDECAR_WEB_PORT ??
          process.env.PORT ??
          0,
      ) || 0;
    server = http.createServer();
    await new Promise((resolve) => {
      server.listen(requestedPort, '127.0.0.1', resolve);
    });
  }

  server.on('request', async (req, res) => {
    const rawUrl = req.url || '/';
    const qIndex = rawUrl.indexOf('?');
    const pathname = qIndex === -1 ? rawUrl : rawUrl.slice(0, qIndex);

    // Authenticate local POST /_studio/notify from studiod.py and reject any
    // browser cross-origin or non-JSON requests.
    const isNotifyPost =
      req.method === 'POST' && pathname === '/_studio/notify';
    if (isNotifyPost) {
      if (req.headers.origin) {
        res.writeHead(403, { 'Content-Type': 'text/plain' });
        res.end('Forbidden: cross-origin notify rejected');
        return;
      }
      if (!isLoopbackHostHeader(req.headers.host)) {
        res.writeHead(403, { 'Content-Type': 'text/plain' });
        res.end('Forbidden: non-loopback Host header rejected');
        return;
      }
      const contentType = String(
        req.headers['content-type'] || '',
      ).toLowerCase();
      if (!contentType.includes('application/json')) {
        res.writeHead(415, { 'Content-Type': 'text/plain' });
        res.end('Unsupported Media Type: expected application/json');
        return;
      }
      if (requireNotifyToken) {
        const providedTok = Buffer.from(
          String(req.headers['x-studio-notify-token'] || ''),
          'utf-8',
        );
        const expectedTokBuf = Buffer.from(notifyToken, 'utf-8');
        if (
          providedTok.length !== expectedTokBuf.length ||
          !crypto.timingSafeEqual(providedTok, expectedTokBuf)
        ) {
          res.writeHead(403, { 'Content-Type': 'text/plain' });
          res.end('Forbidden: invalid or missing notify token');
          return;
        }
      }
    } else if (!verifySidecarAuth(req, expectedToken)) {
      res.writeHead(403, { 'Content-Type': 'text/plain' });
      res.end('Forbidden: invalid or missing sidecar token');
      return;
    }
    if (!isNotifyPost) {
      markUiActivity();
    }

    // Delegate /preload.js and /_sidecar/* to SidecarApp when available.
    if (pathname === '/preload.js' || pathname.startsWith('/_sidecar/')) {
      if (sdkHandler) {
        sdkHandler(req, res);
        return;
      }
      if (pathname === '/preload.js') {
        res.writeHead(200, { 'Content-Type': 'application/javascript' });
        res.end('window.sidecar = window.sidecar || {};');
        return;
      }
      sendJson(res, 200, { views: [{ path: '/', title: 'MuJoCo Studio' }] });
      return;
    }

    const cleanUrl = stripSidecarAuthParams(rawUrl);

    if (pathname.startsWith('/_studio/')) {
      try {
        const handled = await handleCustomStudioRoutes(
          req,
          res,
          pathname,
          cleanUrl,
        );
        if (handled) return;
      } catch (err) {
        if (err && err.code === 'PAYLOAD_TOO_LARGE') {
          if (!res.headersSent) {
            const payload = Buffer.from(
              JSON.stringify({ error: 'Payload too large' }, null, 2),
              'utf-8',
            );
            res.writeHead(413, {
              'Content-Type': 'application/json; charset=utf-8',
              'Content-Length': String(payload.length),
              'Cache-Control': 'no-store',
              'Connection': 'close',
            });
            res.end(payload);
          }
          req.resume();
          const closeTimer = setTimeout(() => {
            if (!req.complete && !req.destroyed) {
              req.destroy();
            }
          }, 250);
          if (typeof closeTimer.unref === 'function') closeTimer.unref();
          return;
        }
        if (!res.headersSent) {
          sendJson(res, 500, { error: 'Internal sidecar error' });
        } else {
          res.end();
        }
        return;
      }
    }

    refreshFromSessionFiles();
    const reqSession = extractRequestSession(req);
    const resolved = resolveSession(reqSession);
    const targetState = resolved.state;
    const isHtmlEntry = pathname === '/' || pathname === '/index.html';
    if (!targetState || targetState.http_port <= 0) {
      if (isHtmlEntry) {
        serveStandbyHtml(req, res);
      } else {
        sendJson(res, 503, { error: 'No active MuJoCo Studio session' });
      }
      return;
    }
    touchSession(resolved.resolvedKey);

    if (isHtmlEntry) {
      proxyHttpToPort(req, res, targetState.http_port, '/', {
        transformHtml: true,
        reqSession,
        onError: () => serveStandbyHtml(req, res),
      });
      return;
    }

    proxyHttpToPort(req, res, targetState.http_port, cleanUrl, {
      transformHtml: false,
      reqSession,
    });
  });

  // Tunnel binary WebSocket upgrades (/state, /ui, /drop) to WebViewer.
  server.on('upgrade', (req, clientSocket, head) => {
    if (!verifySidecarAuth(req, expectedToken)) {
      clientSocket.write('HTTP/1.1 403 Forbidden\r\n\r\n');
      clientSocket.destroy();
      return;
    }

    refreshFromSessionFiles();
    const reqSession = extractRequestSession(req);
    const resolved = resolveSession(reqSession);
    const targetPort = resolved.state ? resolved.state.http_port : 0;
    if (!targetPort || targetPort <= 0) {
      clientSocket.write('HTTP/1.1 503 Service Unavailable\r\n\r\n');
      clientSocket.destroy();
      return;
    }

    clientSocket.setNoDelay(true);
    const cleanPath = stripSidecarAuthParams(req.url || '/');
    const hasUnsafeHeader = req.rawHeaders.some((h) => /[\r\n\0]/.test(h));
    if (!isSafeHttpRequestTarget(cleanPath) || hasUnsafeHeader) {
      clientSocket.write('HTTP/1.1 400 Bad Request\r\n\r\n');
      clientSocket.destroy();
      return;
    }
    const tunnelKey = tunnelKeyFor(cleanPath, targetPort);
    const releaseViewer = addActiveViewer(resolved.resolvedKey);
    const upstreamSocket = net.connect(
      { host: '127.0.0.1', port: targetPort },
      () => {
        upstreamSocket.setNoDelay(true);
        const lines = [`${req.method || 'GET'} ${cleanPath} HTTP/${req.httpVersion || '1.1'}`];
        // Pass headers through unchanged, `Host` too (see proxyHttpToPort).
        for (let i = 0; i < req.rawHeaders.length; i += 2) {
          lines.push(`${req.rawHeaders[i]}: ${req.rawHeaders[i + 1]}`);
        }
        lines.push('', '');
        upstreamSocket.write(lines.join('\r\n'));
        if (head && head.length > 0) {
          upstreamSocket.write(head);
        }
        upstreamSocket.pipe(clientSocket);
        clientSocket.pipe(upstreamSocket);
      },
    );

    const teardown = () => {
      activeUpgradeTeardowns.delete(teardown);
      if (tunnelKey && wsTunnels.get(tunnelKey) === teardown) {
        wsTunnels.delete(tunnelKey);
      }
      releaseViewer();
      upstreamSocket.destroy();
      clientSocket.destroy();
    };
    activeUpgradeTeardowns.add(teardown);
    upstreamSocket.on('error', teardown);
    clientSocket.on('error', teardown);
    upstreamSocket.on('end', teardown);
    clientSocket.on('end', teardown);
    upstreamSocket.on('close', teardown);
    clientSocket.on('close', teardown);

    // A page's session id survives reloads, but its old sockets may not be
    // closed through the sidecar gateway. Without this, the stale /ui tunnel
    // stays the server's controller under the same sid, so the reloaded page
    // is rejected as a spectator and cannot even queue for control.
    if (tunnelKey) {
      const previous = wsTunnels.get(tunnelKey);
      if (previous) {
        previous();
      }
      wsTunnels.set(tunnelKey, teardown);
    }
  });

  const addr = server.address();
  const actualPort = typeof addr === 'object' && addr ? addr.port : 0;

  // Publish 0o600 sidecar info files so `studiod.py` can auto-discover
  // `/_studio/notify` and its per-user `notify_token`. Omit `pid` when running
  // inside an isolated Linux PID namespace so a host `studiod.py` does not
  // check a namespace-local PID against the host process table.
  const sidecarInfo = {
    web_port: actualPort,
    started_at: Date.now(),
    notify_token: notifyToken,
  };
  if (!isolatedPidNamespace) {
    sidecarInfo.pid = process.pid;
  }
  const sidecarInfoPayload = JSON.stringify(sidecarInfo, null, 2);
  for (const sidecarInfoPath of getSidecarInfoPaths(options)) {
    let tmpInfoPath = '';
    try {
      const parentDir = path.dirname(sidecarInfoPath);
      fs.mkdirSync(parentDir, { recursive: true });
      try {
        const existing = fs.lstatSync(sidecarInfoPath);
        if (existing.isSymbolicLink() || !existing.isFile()) continue;
        if (
          typeof process.getuid === 'function' &&
          existing.uid !== process.getuid()
        ) {
          continue;
        }
      } catch (_) {}
      tmpInfoPath = path.join(
        parentDir,
        `.${path.basename(sidecarInfoPath)}.${process.pid}.${crypto.randomBytes(6).toString('hex')}.tmp`,
      );
      fs.writeFileSync(tmpInfoPath, sidecarInfoPayload, {
        encoding: 'utf-8',
        mode: 0o600,
        flag: 'wx',
      });
      if (process.platform !== 'win32') {
        try {
          fs.chmodSync(tmpInfoPath, 0o600);
        } catch (_) {}
      }
      fs.renameSync(tmpInfoPath, sidecarInfoPath);
      tmpInfoPath = '';
    } catch (_) {
      if (tmpInfoPath) {
        try {
          fs.unlinkSync(tmpInfoPath);
        } catch (_) {}
      }
    }
  }

  // Emit handshake JSON line expected by SidecarManager when running standalone.
  if (!sdkHandler && !options.silentHandshake) {
    process.stdout.write(`${JSON.stringify({ web_port: actualPort })}\n`);
  }

  return {
    server,
    port: actualPort,
    state,
    sessions,
    close: () =>
      new Promise((resolve) => {
        clearInterval(pollInterval);
        clearInterval(wsSessionReaperInterval);
        for (const td of Array.from(activeUpgradeTeardowns)) {
          try {
            td();
          } catch (_) {}
        }
        activeUpgradeTeardowns.clear();
        for (const sess of httpWsSessions.values()) {
          try {
            sess.destroyImmediate();
          } catch (_) {}
        }
        httpWsSessions.clear();
        activeViewersBySession.clear();
        controlTokensBySession.clear();
        for (const c of sseClients) {
          try {
            c.res.end();
          } catch (_) {}
        }
        sseClients.clear();
        if (typeof server.closeAllConnections === 'function') {
          server.closeAllConnections();
        }
        server.close(() => resolve());
      }),
  };
}

function isExecutedAsEntrypoint() {
  if (!process.argv[1]) return false;
  try {
    return fs.realpathSync(process.argv[1]) === fs.realpathSync(__filename);
  } catch (_) {
    return path.resolve(process.argv[1]) === path.resolve(__filename);
  }
}

if (isExecutedAsEntrypoint()) {
  startStudioSidecarServer().catch((err) => {
    console.error('[MuJoCo Studio Sidecar] Fatal error:', err);
    process.exit(1);
  });
}
