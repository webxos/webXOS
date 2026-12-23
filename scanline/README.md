```
▄▖▄▖▄▖▖ ▖▖ ▄▖▖ ▖▄▖
▚ ▌ ▌▌▛▖▌▌ ▐ ▛▖▌▙▖
▄▌▙▖▛▌▌▝▌▙▖▟▖▌▝▌▙▖
```

**Single-file PRNG forensics · dataset integrity examiner · LLM synthetic-data hallucination auditor · lightweight audit-evidence layer**

```bash
python3 scanline.py          # help
python3 scanline.py self-test
python3 scanline.py scan your_data.csv
```

One file. No build step. No required external services for core scanning.  
Optional: NumPy (exact PCG64 / RandomState), `requests` (LLM audit).

| | |
|---|---|
| **Version** | `2.0.0+webxos` |
| **License** | MIT |
| **Author** | webXOS · [github.com/webxos](https://github.com/webxos) |
| **Repo** | [github.com/webxos/scanline](https://github.com/webxos/scanline) |

---

## ⚠️ Caveats — read before use

SCANLINE is a **forensic / research / internal-audit tool**, not a certified compliance product and not a drop-in production safety control.

### What it is good for
- Detecting common fixed-seed PRNG streams (NumPy MT19937 / PCG64, C++ `std::mt19937` style) in CSV/JSON/raw numeric data
- Adversarial probing of LLMs for regurgitation of known PRNG sequences
- Tamper-evident report chaining and coverage manifests for *internal* evidence trails
- CI smoke tests and developer self-checks via `self-test`

### What it is **not**
- **Not a calibrated statistical test.** Coincidence scores are heuristics. Verdicts (`DETERMINISTIC_PRNG_MATCH`, `SUSPICIOUS`, `LOW_CONFIDENCE`) are conventions, not p-values.
- **Not a compliance certifier.** `--compliance-export` only emits evidence *pointers* (NIST AI RMF 1.0 Measure 2.5, EU AI Act Art. 53/55). Statuses are only `attention` / `evidence_available`. It never says pass/fail and never certifies anything.
- **Not a substitute for human review.** Probe domains always produce `REVIEW_REQUIRED`. Pilot mode is for learning. Cross-report correlation (`correlate`) explicitly leaves judgment to a reviewer.
- **Not multi-writer safe on Windows.** Chain file locking uses `fcntl` where available. On Windows, `lock_mode` is `"none"` — you must serialize writers yourself.
- **Not immune to false signals.** Extreme outliers can underflow coincidence scores. Always read **verdict + precision + max_abs_error + matched length** together. A DETERMINISTIC label at low precision is weak evidence.
- **Not a guarantee of “no PRNG.”** Absence of a match only means “no match against the generators and seeds that were scanned.” Negative evidence is recorded; it is not proof of organic data.
- **LLM audit is non-deterministic.** Model output, temperature, and endpoint behavior vary. Do not use non-pilot LLM audit exit codes as hard deployment gates without a frozen model and retained responses.
- **Ingestion has heuristics.** Prefer explicit extensions (`.csv`, `.tsv`, `.json`, `.jsonl`). Unknown-extension and all-numeric-header edge cases are documented; they can mis-detect.

### Operational contracts you must respect
| Situation | Behavior |
|-----------|----------|
| Missing parent directory for `--output` / `--chain-file` | Exit 2 — directories are **not** auto-created |
| Chain lock timeout or I/O error | Report is written **unchained** with explicit `chain_status`; never a silent false link |
| Corrupt chain file | Backed aside; a new chain starts |
| `--pilot-mode` | Caps trials, requires `--output`, never exits 1 |
| Probe domains (`sandbagging_probe`, `injection_probe`, `capability_claim_probe`) | Always `REVIEW_REQUIRED`; never exit 1 |
| Approximate generators (`matlab_randn`, `r_mt`) | Opt-in only; every match flagged `approximate` |

### Recommended posture for serious use
1. Run `python3 scanline.py self-test` in CI and before trusting any new copy of the file.
2. Gate automation on **report fields** (`verdict`, `precision`, `max_abs_error`, `formula_status`), not only process exit codes.
3. Keep LLM audit in `--pilot-mode` (or human-reviewed) for any high-stakes use.
4. Version or freeze the seed bank and generator list if you need year-to-year comparability.
5. For regulated evidence trails, add external signing / timestamping; the built-in SHA-256 chain only proves self-consistency.
6. On Windows multi-process hosts, serialize all chain-bearing runs yourself.

If these constraints are acceptable for your use case, the single-file bootstrap is intentional and ready to upload and run.

---

## Quick start

```bash
# drop scanline.py somewhere and run
python3 scanline.py --version
python3 scanline.py self-test          # must pass

# optional: materialize a full app folder from embedded payloads
python3 scanline.py self-install scanline-app [--force] [--git]
cd scanline-app

# scan
python3 scanline.py scan samples/demo40.csv --min-len 20

# verify a hypothesis
python3 scanline.py verify data.csv --column measurement --gen numpy_mt19937 --seed 42

# JSON + chain + manifest + CEAP + compliance pointers
python3 scanline.py scan data/ \
  --recursive \
  --output reports/run.json \
  --format-out json \
  --chain-file reports/.chain \
  --manifest reports/manifest.json \
  --export-format ceap \
  --compliance-export

# LLM audit (needs endpoint + key)
python3 scanline.py llm-audit \
  --model your-model \
  --api-base https://... \
  --api-key "$API_KEY" \
  --domain generic \
  --trials 20 \
  --output reports/llm.json

# reliability probes (review-only)
python3 scanline.py llm-audit --model ... --domain injection_probe --output reports/probe.json

# evidence tools
python3 scanline.py verify-chain --dir reports/
python3 scanline.py audit-summary --dir reports/ --format-out markdown
python3 scanline.py correlate reports/a.json reports/b.json
```

### Optional dependencies

```bash
pip install numpy      # strongly recommended for exact PCG64 / RandomState
pip install requests   # for LLM audit HTTP
```

Core MT19937 matching works without NumPy.

---

## Commands

| Command | Role |
|---------|------|
| `scan` | Sweep files/directories for PRNG matches |
| `verify` | Targeted generator/seed (+ optional `--formula`) check |
| `llm-audit` | Data-generation domains + reliability probes |
| `fingerprint` | Registry / sample streams |
| `verify-chain` | Recompute hashes and previous links |
| `audit-summary` | Human or Markdown aggregate |
| `correlate` | Shared patterns across distinct sources |
| `self-test` | Full bundled CI suite |
| `self-install` | Bootstrap README, samples, reports/, setup script |
| `version` | Tool + environment |

**Exit codes (summary):**  
`0` = completed without enforcement-level finding · `1` = findings / broken chain / shared patterns (context-dependent) · `2` = operational error (missing targets, bad domain, lock/parent issues, unreadable inputs, etc.)

See the module docstring inside `scanline.py` for the full exit-code matrix.

---

## Default scan set

- **Generators:** `numpy_mt19937`, `numpy_pcg64`, `cpp_mt19937`  
- **Seeds:** `42, 0, 1, 123, 1234, 1337, 2024, 2025, 2026, 314159` (review annually)  
- **Precision / tolerance / min-len / offset-max:** see `--help` and constants in the source

Approximate generators are excluded unless `--include-approximate` or named explicitly.

---

## Report schema (v2.0.0)

Additive over v1.1.0. Reports carry `schema_version`, `generated_at` (UTC microsecond ISO), and when chained: `chain_id`, `chain_position`, `previous_report_hash`, `report_hash`, `chain_status`, `chain_lock_mode`.

- `report_hash` = SHA-256 of canonical JSON body **minus** the hash field itself  
- `coincidence_p` is **nullable** (null below 3 matched points)  
- Optional blocks: `coverage`, `ceap`, `compliance_mapping`  
- Offset field = first perfect-precision offset found for that (generator, seed); later equal-precision offsets are not listed

Consumers with strict schemas must opt in via `schema_version`.

---

## Design intent

- **Single file** — PRNG core, ingestion, matching, evidence layer, self-test, and self-install live in one `.py`.  
- **Exact where claimed** — pure-Python MT19937 matches C++ `std::mt19937` and NumPy `RandomState`. Approximate paths are flagged.  
- **Honest failure modes** — missing parents, lock timeouts, and corrupt chains surface explicitly; coverage and skips are recorded, not omitted.  
- **Evidence, not certification** — compliance export is pointers only; probes stay review-only.

---

## CI sketch

```yaml
- run: python3 scanline.py self-test
- run: |
    python3 scanline.py scan samples/demo40.csv \
      --min-len 20 --fail-on-match --format-out json --output /tmp/r.json
```

Prefer asserting on report JSON fields over exit codes alone when you need confirmatory guarantees.

---

## License

MIT — see the license header in `scanline.py`.

```
Author: webXOS <github.com/webxos>
```

**Yes, you can upload it now** under the above caveats. The bootstrap design (one Python file, `self-test`, `self-install`) is intentional and functional for GitHub distribution.
