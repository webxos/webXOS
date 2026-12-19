"""
RATTLESNAKE off-chain API
Skins · purchases · players · scores · leaderboard
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from database import get_db, init_db
from models import (
    ConfirmPurchaseIn,
    ConfirmPurchaseOut,
    LeaderboardEntry,
    LeaderboardOut,
    PlayerOut,
    PreparePurchaseIn,
    PreparePurchaseOut,
    PurchaseRow,
    ScoreIn,
    ScoreOut,
    ScoreRow,
    SkinOut,
    SkinRow,
)
from services.player_service import (
    get_or_create_player,
    player_to_dict,
    unlock_skin,
    update_high_score,
)
from services.solana_service import usdc_to_atomic, verify_usdc_transfer

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(
    title="RATTLESNAKE API",
    version="1.0.0",
    description="Off-chain backend for the RATTLESNAKE Solana snake game",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "network": settings.solana_network,
        "program_id": settings.program_id,
    }


# ── Skins ─────────────────────────────────────────────────────────────────────

@app.get("/skins", response_model=dict)
async def list_skins(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(SkinRow).where(SkinRow.active.is_(True)).order_by(SkinRow.sort_order)
    )
    rows = result.scalars().all()
    skins = [
        SkinOut(
            id=r.id,
            name=r.name,
            price_usdc=float(r.price_usdc),
            preview_css=r.preview_css or "",
            rarity=r.rarity,
        )
        for r in rows
    ]
    return {"skins": [s.model_dump() for s in skins]}


# ── Players ───────────────────────────────────────────────────────────────────

@app.get("/players/{wallet}", response_model=PlayerOut)
async def get_player(wallet: str, db: AsyncSession = Depends(get_db)):
    player = await get_or_create_player(db, wallet.strip())
    data = await player_to_dict(player)
    return PlayerOut(**data)


# ── Purchases ─────────────────────────────────────────────────────────────────

@app.post("/purchases/prepare", response_model=PreparePurchaseOut)
async def prepare_purchase(
    body: PreparePurchaseIn,
    db: AsyncSession = Depends(get_db),
):
    wallet = body.wallet.strip()
    skin = await db.get(SkinRow, body.skin_id)
    if not skin or not skin.active:
        raise HTTPException(404, "Skin not found")

    if float(skin.price_usdc) <= 0:
        # Free skin — unlock immediately
        player = await unlock_skin(db, wallet, skin.id, paid_usdc=0.0)
        # Still return a prepare payload so the client flow is uniform
        purchase_id = str(uuid.uuid4())
        db.add(
            PurchaseRow(
                id=purchase_id,
                wallet=wallet,
                skin_id=skin.id,
                amount_usdc=0.0,
                status="confirmed",
                signature="FREE",
                confirmed_at=datetime.utcnow(),
            )
        )
        await db.commit()
        return PreparePurchaseOut(
            purchase_id=purchase_id,
            amount_usdc=0.0,
            treasury=settings.treasury_wallet or "",
            usdc_mint=settings.usdc_mint,
            skin_id=skin.id,
            message="Free skin — already unlocked",
        )

    purchase_id = str(uuid.uuid4())
    db.add(
        PurchaseRow(
            id=purchase_id,
            wallet=wallet,
            skin_id=skin.id,
            amount_usdc=float(skin.price_usdc),
            status="pending",
        )
    )
    await db.commit()

    return PreparePurchaseOut(
        purchase_id=purchase_id,
        amount_usdc=float(skin.price_usdc),
        treasury=settings.treasury_wallet or "",
        usdc_mint=settings.usdc_mint,
        skin_id=skin.id,
        message=(
            f"Transfer {skin.price_usdc} USDC to treasury, then call /purchases/confirm "
            f"with the transaction signature."
        ),
        serialized_tx=None,  # wire program tx builder here when PROGRAM_ID is live
    )


@app.post("/purchases/confirm", response_model=ConfirmPurchaseOut)
async def confirm_purchase(
    body: ConfirmPurchaseIn,
    db: AsyncSession = Depends(get_db),
):
    purchase = await db.get(PurchaseRow, body.purchase_id)
    if not purchase:
        raise HTTPException(404, "Purchase not found")
    if purchase.wallet != body.wallet.strip():
        raise HTTPException(400, "Wallet mismatch")
    if purchase.status == "confirmed":
        player = await get_or_create_player(db, purchase.wallet)
        data = await player_to_dict(player)
        return ConfirmPurchaseOut(
            status="unlocked",
            skin_id=purchase.skin_id,
            unlocked_skins=data["unlocked_skins"],
        )

    # Free path
    if float(purchase.amount_usdc) <= 0 or body.signature == "FREE":
        player = await unlock_skin(db, purchase.wallet, purchase.skin_id, 0.0)
        purchase.status = "confirmed"
        purchase.signature = body.signature or "FREE"
        purchase.confirmed_at = datetime.utcnow()
        await db.commit()
        data = await player_to_dict(player)
        return ConfirmPurchaseOut(
            status="unlocked",
            skin_id=purchase.skin_id,
            unlocked_skins=data["unlocked_skins"],
        )

    # On-chain verification
    ok, reason = await verify_usdc_transfer(
        body.signature,
        expected_dest=settings.treasury_wallet,
        expected_mint=settings.usdc_mint,
        min_amount_atomic=usdc_to_atomic(float(purchase.amount_usdc)),
        source_wallet=purchase.wallet,
    )
    if not ok:
        purchase.status = "failed"
        await db.commit()
        return ConfirmPurchaseOut(status="failed", error=reason)

    player = await unlock_skin(
        db, purchase.wallet, purchase.skin_id, paid_usdc=float(purchase.amount_usdc)
    )
    purchase.status = "confirmed"
    purchase.signature = body.signature
    purchase.confirmed_at = datetime.utcnow()
    await db.commit()

    data = await player_to_dict(player)
    return ConfirmPurchaseOut(
        status="unlocked",
        skin_id=purchase.skin_id,
        unlocked_skins=data["unlocked_skins"],
    )


# ── Scores ────────────────────────────────────────────────────────────────────

@app.post("/scores", response_model=ScoreOut)
async def submit_score(body: ScoreIn, db: AsyncSession = Depends(get_db)):
    if body.score > settings.max_score_per_submit:
        raise HTTPException(400, f"Score exceeds max ({settings.max_score_per_submit})")

    wallet = body.wallet.strip()
    player, improved = await update_high_score(db, wallet, body.score)

    db.add(
        ScoreRow(wallet=wallet, score=body.score, skin_id=body.skin_id or "default")
    )
    await db.commit()

    from models import PlayerRow as PR

    better = await db.execute(
        select(func.count()).select_from(PR).where(PR.high_score > player.high_score)
    )
    rank = int(better.scalar() or 0) + 1

    return ScoreOut(
        accepted=True,
        high_score=int(player.high_score),
        rank=rank,
        message="New high score!" if improved else "Score recorded",
    )


# ── Leaderboard ───────────────────────────────────────────────────────────────

@app.get("/leaderboard", response_model=LeaderboardOut)
async def leaderboard(
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    from models import PlayerRow as PR

    result = await db.execute(
        select(PR).where(PR.high_score > 0).order_by(desc(PR.high_score)).limit(limit)
    )
    rows = result.scalars().all()
    entries = []
    for i, r in enumerate(rows, start=1):
        skins = []
        try:
            import json
            skins = json.loads(r.unlocked_skins or "[]")
        except Exception:
            skins = ["default"]
        skin_id = skins[-1] if skins else "default"
        entries.append(
            LeaderboardEntry(
                rank=i,
                wallet=r.wallet,
                score=int(r.high_score),
                skin_id=skin_id,
            )
        )
    return LeaderboardOut(entries=entries)


# ── Admin (optional) ──────────────────────────────────────────────────────────

@app.post("/admin/skins")
async def admin_upsert_skin(
    skin: SkinOut,
    x_api_key: Optional[str] = Header(None),
    db: AsyncSession = Depends(get_db),
):
    if x_api_key != settings.admin_api_key:
        raise HTTPException(401, "Invalid admin key")
    row = await db.get(SkinRow, skin.id)
    if row:
        row.name = skin.name
        row.price_usdc = skin.price_usdc
        row.preview_css = skin.preview_css
        row.rarity = skin.rarity
        row.active = True
    else:
        db.add(
            SkinRow(
                id=skin.id,
                name=skin.name,
                price_usdc=skin.price_usdc,
                preview_css=skin.preview_css,
                rarity=skin.rarity,
                active=True,
            )
        )
    await db.commit()
    return {"ok": True, "id": skin.id}
