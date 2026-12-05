```
▄▖      ▄▖   ▘▗ ▗     
▌▌▛▌█▌▛▌▐ ▌▌▌▌▜▘▜▘█▌▛▘
▙▌▙▌▙▖▌▌▐ ▚▚▘▌▐▖▐▖▙▖▌ 
  ▌
```
**v2.9.2**

**A single-file, self-contained local dashboard for reading X/Twitter — served entirely from memory by a Python launcher, with a server-side fetch relay that routes around the dead public Nitter infrastructure.**

[![Version](https://img.shields.io/badge/version-2.8.3-blue.svg)](opentwitter.py)
[![Python](https://img.shields.io/badge/python-3.7%2B-yellow.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Single File](https://img.shields.io/badge/single--file-yes-brightgreen.svg)](opentwitter.py)

---

`opentwitter.py` is a **single-file launcher + PWA** for OpenTwitter. It embeds the entire web app — HTML, JavaScript, CSS, service worker, manifest, and PNG icons — as Python constants and serves everything **from memory** over `http://127.0.0.1:<port>`.

Copy the file anywhere and run it. Nothing is written next to the script; the launcher's directory stays pristine. There is no build step, no `npm install`, no dependency manifest — just one Python file and a browser.

---

Public Nitter instances now largely serve bot-check/Anubis challenge pages or have search disabled outright, and the free CORS proxies time out or return 5xx on top of them. The old browser-only approach — fetch RSS through a public CORS proxy — is effectively dead.

OpenTwitter's response is to **move the fetching to a place CORS never applies**: this launcher process. The Python server exposes `/api/fetch`, performs the bridge RSS request server-side, and hands the body back to the PWA on the same origin it already serves the app from. The flaky public-proxy hop disappears entirely when the app runs under the launcher.

The app also stays honest about the state of the world: keyword live search is broken industry-wide right now, and the UI says so instead of pretending otherwise.

---

## Features

- **Single file, zero dependencies** — Python 3.7+ stdlib only; no `pip install`
- **Served entirely from memory** — no files written to disk next to the script
- **Built-in SSRF-hardened relay** — DNS pinning, manual redirect re-validation, per-user LRU disk cache
- **Parallel Web-Worker fan-out** — all bridges scraped concurrently, with a main-thread shim fallback
- **Live per-source status panel** — spinner plus one live line per source (`⠿ FETCHING`, `✓ RSS OK`, `✗ bot challenge page`, `✗ HTTP 451`, `✗ DNS lookup failed`)
- **Single minimal input surface** — a CLI dock with 23 slash commands; `/` or `Ctrl+K` to focus
- **Graceful cache fallback** — total live failure offers a one-click **SWITCH TO CACHE** button (v2.8.3)
- **Self-healing settings** — empty or all-invalid stored bridge lists are rewritten with current defaults
- **Offline-capable PWA** — installable via the real embedded icons; service worker precaches the shell
- **Safe exports** — Excel-first CSV (CRLF + BOM + OWASP formula guard), TSV with the same guard, and non-injectable Markdown
- **Local-first storage** — IndexedDB for `search_cache` and `liked_tweets`, with idempotent legacy-id migration

---

## Requirements

- **Python 3.7+** (stdlib only — no `pip install` needed)
- A modern browser with Service Worker and IndexedDB support (current Chromium, Firefox, or Safari)

Optional: `chmod +x opentwitter.py` and run it directly via its shebang.

---

## Quick Start

```bash
cd /folder/ (the folder you put the python file in)
python3 opentwitter.py
```
---

## The launcher will:

1. Verify the embedded assets and the service-worker version token.
2. Bind a local HTTP server (default port `8080`, retrying up to 50 ports on conflict).
3. Open your default browser once the server is ready.
4. Boot the PWA — which immediately runs a **live fan-out** for the starter timelines (`@NASA`, `@BBCBreaking`).

---

## Basic CLI Commands

| Flag | Description |
|---|---|
| `--port N` | Port to bind (default `8080`). Retries upward on conflict. |
| `--open` | Open the browser on startup (default). |
| `--no-open` | Do **not** open the browser; just serve. |

```bash
python opentwitter.py --port 9000 --no-open
```
---

# Advanced Info

Every PWA asset is served by `OpenTwitterHandler` directly from embedded constants:

| Route | Served From |
|---|---|
| `/`, `/feed`, `/opentwitter`, `/opentwitter.html`, `/_/feed/opentwitter` | `OPENTWITTER_HTML` |
| `/sw.js` | `SERVICE_WORKER_CODE` (version-substituted) |
| `/manifest.webmanifest` | `MANIFEST_CODE` |
| `/icon-192.png`, `/icon-512.png` | Embedded PNG payloads (IHDR-validated) |
| `/api/health` | Relay availability probe |
| `/api/fetch?url=…` | Server-side RSS relay |

Non-core paths resolve only against the script's own directory (never the process CWD) and 404 in practice. The relay's TTL/LRU disk cache lives in the **system temp directory** under a per-user hashed name — the launcher's directory stays pristine.

The HTTP server is a `ThreadingHTTPServer`: the relay fetch can take seconds, and a single-threaded server would freeze page serving during every live fetch.

### The Relay (`/api/fetch`)

The relay performs bridge RSS requests server-side with browser-like headers, a 15-second hard timeout, and a 2 MB body cap. It is hardened against SSRF:

- **HTTPS only** — strict hostname validation, no userinfo, default port only (`:443` normalized).
- **DNS pinning** — the hostname is resolved once, every answer must be a public address, and the validated IP is dialed directly while TLS SNI and certificate verification stay bound to the original hostname. The DNS-rebinding TOCTOU gap is closed.
- **Manual redirects** (maximum 3), with the full guard re-run on every hop; `http://` downgrades are refused.
- **Origin/Host check** refuses cross-origin drive-by use; responses are `no-store`.
- **RSS validity gate** — a hostile bridge answering HTTP 200 with an Anubis/bot-check HTML page can no longer pass for a healthy bridge.
- **Per-user LRU disk cache** — 300 s TTL, 200-entry cap, atomic temp-file writes, `X-OT-Cache: HIT|MISS` marker, true LRU (recency via mtime, freshness via header).
- **Proxy support** — honors `HTTPS_PROXY`/`NO_PROXY` with CONNECT tunneling; pinning is preserved end-to-end, so a proxy cannot re-point the identity check.

### Live Fan-Out

All sources are scraped **in parallel inside a Web Worker** (blob-constructed, relay transport via `/api/fetch` when served by the launcher, public CORS-proxy rotation otherwise). Per-source start/done messages stream back as they settle; the main thread applies an RSS-validity gate and `DOMParser` parse per source the moment it lands, then renders.

The tweet grid shows a **centered searching panel** with one live line per source. Partial success hides the panel and renders tweets; total failure keeps the panel with a failure summary and a **RETRY** button. Since v2.8.3, total failure also re-reads `search_cache` for the same query and renders any cached matches, with a one-click **SWITCH TO CACHE** button when none are found.

If the Worker cannot be constructed, an interface-identical main-thread shim runs the same fan-out — the fan-out never silently degrades.

### The CLI Dock

The app has a single robust input — the CLI dock. Slash commands cover the full query surface:

| Command | Purpose |
|---|---|
| `/user @handle` | Fetch a user's profile RSS timeline |
| `/multi @a @b …` | Fan out across multiple handles |
| `word1 word2` | Keyword search (via search-RSS bridges) |
| `/phrase "exact"` | Exact-phrase match |
| `/any a b` / `/none a b` | OR-group / exclusion words |
| `/tag #foo` | Hashtag filter |
| `/since YYYY-MM-DD` / `/until YYYY-MM-DD` | Local-midnight date bounds |
| `/scope seed\|cache\|liked\|live` | Result source |
| `/live on\|off` | Toggle the live gate |
| `/limit N` / `/loadall` | Result cap / full render |
| `/sort relevance\|date\|popularity` | Re-sort current results |
| `/bridge`, `/bridge reset`, `/proxy <url>` | Manage bridges/proxies |
| `/seed`, `/clear`, `/stats`, `/help` | Utilities |

Press `/` or `Ctrl+K` to jump to the input; `Enter` submits.

---

### Bridges & Proxies

The default bridge list (reordered in v2.8.3, never assumed alive):

1. **`nitter.netbub.com`** — the one bridge verified serving real profile RSS
2. `xcancel.com`, `nitter.lacontrevoie.fr`, `nitter.projectsegfau.lt`, `nitter.privacyredirect.com`, `nitter.cz`, `nitter.kuuro.net`, `twiiit.com`, `nitter.tiekoetter.com`
3. Legacy tails (`nitter.click`, `nitter.r4fo.com`, `nitter.meowing.monster`) — kept last, status noted in comments

A **boot probe** verifies which pairs work, rotates the winner to the front of both the bridge and proxy lists, and persists it to the settings store. Empty or all-invalid stored bridge lists are healed automatically. `/bridge` stays editable.

The public CORS-proxy rotation (`codetabs`, `corsproxy`, then `allorigins`) is the fallback for static-server and PWA-offline serving modes.

---

### Important Caveats

- **Keyword live search is broken industry-wide right now.** Public Nitter search endpoints serve bot challenges or HTTP 403/451. `/user @handle` (profile RSS) is the path that still sometimes works. This is documented in the app's `/help` modal. v2.8.3's keyword-only fan retries once as profile fetches for a small high-signal account set, with the local filter as the final gate.
- **Liked tweets appear only in the `liked` scope** (`/scope liked`), never merged into `live+cache`.
- **CSV exports are Excel-first**: CRLF rows, UTF-8 BOM, and an OWASP apostrophe formula guard. Strict RFC 4180 readers will show the apostrophe as literal data.
- **FNV-1a ids are non-cryptographic**, used for dedupe and ranking only; a dual-hash (FNV-1a + djb2) 64-bit id guards against collisions at archive scale.
- **`unsafe-inline` in the CSP is unavoidable** for a single-inline-document app. The policy is defense-in-depth for external resource loading; the real XSS defense remains `escapeHtml` / `escapeAttr` / `validateUrl`.

---

### Architecture Notes

- **`ThreadingHTTPServer`** — the relay fetch can take seconds; a single-threaded server would freeze page serving during every live fetch.
- **Service worker** — network-first for documents with a cached `/opentwitter.html` shell fallback (503 only as last resort), cache-first for static assets, never intercepts `/api/*`. Precache uses `Promise.allSettled` with a one-shot retry and per-asset failure reasons.
- **`FanOutQueue`** — owns one resume timer via `scheduleResume()`; successful and give-up tasks clear `backoffTime`, `resumeAt`, and the timer handle. Upstream 429s propagate for global backoff; non-429 failures leave the 429 backoff state untouched.
- **JEV relevance ranking** — lazy, chunked (2500 vectors per event-loop yield), and versioned (`jevVer`) so stale tokenizer output recomputes once. `tokenize()` is bounded (4000-char slice, 8000-token cap).
- **IndexedDB** — one-shot `init()` (late `onsuccess`/`onerror` ignored), `onblocked` feedback, and `migrateLegacyIds()` re-keys legacy 8-hex records idempotently at boot.
- **Transport chain** — sticky winner transport first, then the launcher relay (when `/api/health` proved it at boot), then the public CORS-proxy rotation. The sticky winner is only ever set on success and explicitly reset on total failure.

---

### Security Posture

The launcher's attack surface is deliberately small:

- Binds `127.0.0.1` only; serves the embedded app plus the SSRF-hardened relay.
- Never exposes the process CWD or arbitrary local files.
- Embedded icons are validated (PNG magic + IHDR length + CRC + declared dimensions) with a two-deep fallback chain ending in hardcoded, pre-verified literals.
- A version-token fail-fast refuses to start if the service-worker template substitution broke (checked after `--help`, so help still works).
- CSV/TSV exports neutralize formula injection with a leading-whitespace-tolerant guard; Markdown exports use a single-pass `markdownEscape()` with line-start-aware structural escaping and `%5C` URL encoding.
- `/api/health` and `/api/fetch` responses sit inside the handler's client-disconnect guard, so an abandoned browser request cannot dump a socketserver traceback.

---

### Verification

The changelog embedded in the file documents sixteen rounds of audit remediation. The shipped verification tooling (referenced as `scripts/make_report.sh` and `download/VERIFICATION_REPORT.txt`) regenerates, from this exact file:

- `python -m py_compile` (plain **and** under `-W error::SyntaxWarning`)
- `pyflakes` (clean)
- `node --check` on the extracted app JS and service worker
- A **26+ case Python suite** — SSRF guard, DNS pinning, manual redirect re-validation (including `http` downgrade and `:8443` refusal), TTL/LRU disk cache, origin check, icon IHDR validation, proxy-warning concurrency, warm-up 503 readiness
- A **20+ case JS suite** — escaping model, markdown non-injection, query compiler with NaN date bounds, consecutive-call hashtag statefulness, tokenize bounds, stale-vector recompute, sort-cloning isolation, `FanOutQueue` timer clears, transport pre-gates, `/none` forms, CSV/TSV formula guards, live-gate scope resolution, no-bridges DOM assertions
- A **37+ case launcher smoke suite** — real boot, every PWA route and content type, `/api/health` relay payload, every `/api/fetch` SSRF refusal class, port-conflict retry bind, one real outbound relay fetch, clean Ctrl+C shutdown

The report carries verbatim commands and verbatim output, not summaries. The report is authoritative wherever prose and grep disagree.

---

## License

MIT License

Copyright (c) WebXOS Software
