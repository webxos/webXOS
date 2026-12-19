"""Async DB session + bootstrap default skins."""

import json
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from config import get_settings
from models import Base, SkinRow

settings = get_settings()
engine = create_async_engine(settings.database_url, echo=False)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

DEFAULT_SKINS = [
    {
        "id": "default",
        "name": "Classic Rattle",
        "price_usdc": 0.0,
        "preview_css": "background:#14f195",
        "rarity": "free",
        "sort_order": 0,
    },
    {
        "id": "solana_green",
        "name": "Solana Green",
        "price_usdc": 0.50,
        "preview_css": "background:linear-gradient(90deg,#14f195,#9945ff)",
        "rarity": "common",
        "sort_order": 1,
    },
    {
        "id": "phantom_purple",
        "name": "Phantom Purple",
        "price_usdc": 0.75,
        "preview_css": "background:linear-gradient(90deg,#ab9ff2,#4e44ce)",
        "rarity": "uncommon",
        "sort_order": 2,
    },
    {
        "id": "rattle_gold",
        "name": "Rattle Gold",
        "price_usdc": 1.50,
        "preview_css": "background:linear-gradient(90deg,#f0c14b,#c9940a)",
        "rarity": "rare",
        "sort_order": 3,
    },
    {
        "id": "percolator_chrome",
        "name": "Percolator Chrome",
        "price_usdc": 2.00,
        "preview_css": "background:linear-gradient(90deg,#c0c0c0,#4a4a4a)",
        "rarity": "epic",
        "sort_order": 4,
    },
    {
        "id": "webxos_neon",
        "name": "WebXOS Neon",
        "price_usdc": 3.00,
        "preview_css": "background:linear-gradient(90deg,#ff00ff,#00ffff)",
        "rarity": "legendary",
        "sort_order": 5,
    },
]


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with SessionLocal() as session:
        from sqlalchemy import select

        result = await session.execute(select(SkinRow).limit(1))
        if result.scalar_one_or_none() is None:
            for s in DEFAULT_SKINS:
                session.add(SkinRow(**s, active=True))
            await session.commit()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with SessionLocal() as session:
        yield session
