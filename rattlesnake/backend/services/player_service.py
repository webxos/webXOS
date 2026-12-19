"""Player unlock + score helpers."""

from __future__ import annotations

import json
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models import PlayerRow


def _parse_skins(raw: str) -> list[str]:
    try:
        data = json.loads(raw or "[]")
        return list(data) if isinstance(data, list) else ["default"]
    except Exception:
        return ["default"]


def _dump_skins(skins: list[str]) -> str:
    uniq = sorted(set(skins) | {"default"})
    return json.dumps(uniq)


async def get_or_create_player(session: AsyncSession, wallet: str) -> PlayerRow:
    row = await session.get(PlayerRow, wallet)
    if row:
        return row
    row = PlayerRow(
        wallet=wallet,
        high_score=0,
        total_paid_usdc=0.0,
        unlocked_skins='["default"]',
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return row


async def unlock_skin(
    session: AsyncSession,
    wallet: str,
    skin_id: str,
    paid_usdc: float = 0.0,
) -> PlayerRow:
    player = await get_or_create_player(session, wallet)
    skins = _parse_skins(player.unlocked_skins)
    if skin_id not in skins:
        skins.append(skin_id)
        player.unlocked_skins = _dump_skins(skins)
    player.total_paid_usdc = float(player.total_paid_usdc or 0) + paid_usdc
    await session.commit()
    await session.refresh(player)
    return player


async def update_high_score(
    session: AsyncSession,
    wallet: str,
    score: int,
) -> tuple[PlayerRow, bool]:
    """Returns (player, improved)."""
    player = await get_or_create_player(session, wallet)
    improved = score > int(player.high_score or 0)
    if improved:
        player.high_score = score
        await session.commit()
        await session.refresh(player)
    return player, improved


async def player_to_dict(player: PlayerRow) -> dict:
    return {
        "wallet": player.wallet,
        "unlocked_skins": _parse_skins(player.unlocked_skins),
        "high_score": int(player.high_score or 0),
        "total_paid_usdc": float(player.total_paid_usdc or 0),
    }
