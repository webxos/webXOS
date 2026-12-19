# RATTLESNAKE — Solana Backend

**On-chain Rattle program + off-chain API for the RATTLESNAKE browser game.**

This package contains:

- **`programs/rattlesnake/`** — Core Solana program written in `.rattle` (skins, purchases, player state)
- **`backend/`** — FastAPI off-chain service (catalog, payment verification, unlocks, leaderboard)
- **`idl/`** — Interface definition for clients
- **`client/ts/`** — TypeScript helpers the megalith `index.html` (or a thin wrapper) can call
- **`GUIDE_HTML_INTEGRATION.md`** — How to wire the large single-file HTML game to this backend

> The game itself (`index.html`) is **not** included. See the integration guide.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│  Browser (megalith index.html)                              │
│  • Classic Snake loop                                       │
│  • Wallet adapter (Phantom / Solflare)                      │
│  • Calls backend API + signs Solana txs                     │
└───────────────────────┬────────────────────▲────────────────┘
                        │                    │
           REST / JSON  │                    │  tx signatures
                        ▼                    │
┌─────────────────────────────────────────────────────────────┐
│  Off-chain API  (backend/)  — FastAPI                       │
│  • GET  /skins                                              │
│  • POST /purchases/prepare                                  │
│  • POST /purchases/confirm                                  │
│  • GET  /players/{wallet}                                   │
│  • POST /scores                                             │
│  • GET  /leaderboard                                        │
└───────────────────────┬─────────────────────────────────────┘
                        │  verify / submit
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  On-chain Program  (programs/rattlesnake/*.rattle)          │
│  • initialize                                               │
│  • register_player                                          │
│  • purchase_skin  (USDC or SOL → treasury, mint receipt)    │
│  • record_score                                             │
│  • Accounts: Config, Player, SkinReceipt                    │
└─────────────────────────────────────────────────────────────┘
```

---

## Quick Start (local)

```bash
# 1. Off-chain API
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example ../.env   # edit keys
uvicorn main:app --reload --port 8090

# 2. (Optional) Build Rattle program when toolchain is available
# rattlec programs/rattlesnake/src/lib.rattle -o target/rattlesnake.so
```

API docs: http://localhost:8090/docs

---

## Environment

See `.env.example`. Critical vars:

| Variable | Purpose |
|----------|---------|
| `SOLANA_RPC_URL` | Mainnet / devnet RPC |
| `TREASURY_WALLET` | Receives USDC/SOL for skins |
| `USDC_MINT` | SPL USDC mint address |
| `PROGRAM_ID` | Deployed RATTLESNAKE program id |
| `DATABASE_URL` | SQLite/Postgres for off-chain unlock cache & leaderboard |

---

## License

Apache-2.0
