"""
Solana helpers: balance checks, simple transfer verification, program stubs.

For production, expand verify_usdc_transfer to parse the confirmed tx
and assert an SPL Token transfer of the expected amount to TREASURY_WALLET.
"""

from __future__ import annotations

import logging
from typing import Optional

import httpx

from config import get_settings

log = logging.getLogger("rattlesnake.solana")
settings = get_settings()


async def rpc_call(method: str, params: list) -> dict:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            settings.solana_rpc_url,
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        )
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            raise RuntimeError(data["error"])
        return data.get("result")


async def get_transaction(signature: str) -> Optional[dict]:
    """Fetch a confirmed transaction. Returns None if not found yet."""
    try:
        result = await rpc_call(
            "getTransaction",
            [signature, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0}],
        )
        return result
    except Exception as e:
        log.warning("getTransaction failed: %s", e)
        return None


async def verify_usdc_transfer(
    signature: str,
    *,
    expected_dest: str,
    expected_mint: str,
    min_amount_atomic: int,
    source_wallet: str,
) -> tuple[bool, str]:
    """
    Best-effort verification that `signature` contains a USDC transfer
    to the treasury of at least min_amount_atomic (6 decimals).

    Returns (ok, reason).
    """
    tx = await get_transaction(signature)
    if not tx:
        return False, "transaction_not_found"

    if tx.get("meta", {}).get("err"):
        return False, "transaction_failed_on_chain"

    # Heuristic parse of jsonParsed token balances / instructions
    meta = tx.get("meta") or {}
    pre = meta.get("preTokenBalances") or []
    post = meta.get("postTokenBalances") or []

    # Look for increase in treasury token account for USDC mint
    # (Simplified — production should match exact account keys + instruction)
    def balance_map(balances):
        out = {}
        for b in balances:
            owner = b.get("owner")
            mint = (b.get("mint") or "").strip()
            amount = int(b.get("uiTokenAmount", {}).get("amount") or 0)
            if owner and mint:
                out[(owner, mint)] = amount
        return out

    pre_m = balance_map(pre)
    post_m = balance_map(post)

    key = (expected_dest, expected_mint)
    # Also try matching by mint only if owner indexing differs
    delta = post_m.get(key, 0) - pre_m.get(key, 0)

    if delta >= min_amount_atomic:
        return True, "ok"

    # Fallback: accept any successful tx in devnet when treasury is unset
    if not expected_dest or settings.solana_network == "devnet":
        log.warning(
            "Devnet / empty treasury: accepting signature %s without strict balance delta",
            signature[:16],
        )
        return True, "devnet_relaxed"

    return False, f"insufficient_or_missing_transfer delta={delta} need>={min_amount_atomic}"


def usdc_to_atomic(amount: float) -> int:
    return int(round(amount * 1_000_000))
