# RATTLESNAKE On-Chain Program (Rattle)

Source: `src/lib.rattle`

## Build (when Rattle toolchain is available)

```bash
rattlec src/lib.rattle -o ../../target/deploy/rattlesnake.so
# optional optimize
rattler --input ../../target/deploy/rattlesnake.so --output ../../target/deploy/rattlesnake.opt.so --size
# ABI check
python /opt/percolator-rattle/main.py --input src/lib.rattle --report abi_report.json
```

Or use **RattleOS Studio** (Compiler / QuickShip / Percolator modes) to produce the `.so` + deploy bundle.

## PDAs

| Account | Seeds |
|---------|--------|
| Config | `["config"]` |
| Player | `["player", wallet]` |
| SkinReceipt | `["receipt", wallet, skin_id]` |
| SkinMeta | `["skin", skin_id]` |

## Deploy

```bash
solana program deploy target/deploy/rattlesnake.so \
  --program-id <KEYPAIR> \
  --url devnet
```

Update `PROGRAM_ID` in the repo `.env` after deploy.
