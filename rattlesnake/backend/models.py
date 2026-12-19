"""SQLAlchemy models + Pydantic schemas."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field
from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class PlayerRow(Base):
    __tablename__ = "players"

    wallet: Mapped[str] = mapped_column(String(64), primary_key=True)
    high_score: Mapped[int] = mapped_column(Integer, default=0)
    total_paid_usdc: Mapped[float] = mapped_column(Float, default=0.0)
    unlocked_skins: Mapped[str] = mapped_column(Text, default='["default"]')  # JSON array
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class PurchaseRow(Base):
    __tablename__ = "purchases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    wallet: Mapped[str] = mapped_column(String(64), index=True)
    skin_id: Mapped[str] = mapped_column(String(64))
    amount_usdc: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(32), default="pending")  # pending|confirmed|failed
    signature: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    confirmed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class ScoreRow(Base):
    __tablename__ = "scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    wallet: Mapped[str] = mapped_column(String(64), index=True)
    score: Mapped[int] = mapped_column(Integer)
    skin_id: Mapped[str] = mapped_column(String(64), default="default")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class SkinRow(Base):
    __tablename__ = "skins"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    price_usdc: Mapped[float] = mapped_column(Float)
    preview_css: Mapped[str] = mapped_column(Text, default="")
    rarity: Mapped[str] = mapped_column(String(32), default="common")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    sort_order: Mapped[int] = mapped_column(Integer, default=0)


# ── Pydantic API schemas ─────────────────────────────────────────────────────

class SkinOut(BaseModel):
    id: str
    name: str
    price_usdc: float
    preview_css: str = ""
    rarity: str = "common"


class PlayerOut(BaseModel):
    wallet: str
    unlocked_skins: list[str]
    high_score: int
    total_paid_usdc: float = 0.0


class PreparePurchaseIn(BaseModel):
    wallet: str = Field(..., min_length=32, max_length=64)
    skin_id: str


class PreparePurchaseOut(BaseModel):
    purchase_id: str
    amount_usdc: float
    treasury: str
    usdc_mint: str
    skin_id: str
    message: str
    # Optional: base64 serialized versioned transaction for program call
    serialized_tx: Optional[str] = None


class ConfirmPurchaseIn(BaseModel):
    purchase_id: str
    signature: str
    wallet: str


class ConfirmPurchaseOut(BaseModel):
    status: str
    skin_id: Optional[str] = None
    unlocked_skins: Optional[list[str]] = None
    error: Optional[str] = None


class ScoreIn(BaseModel):
    wallet: str
    score: int = Field(..., ge=0)
    skin_id: str = "default"


class ScoreOut(BaseModel):
    accepted: bool
    high_score: int
    rank: Optional[int] = None
    message: str = ""


class LeaderboardEntry(BaseModel):
    rank: int
    wallet: str
    score: int
    skin_id: str


class LeaderboardOut(BaseModel):
    entries: list[LeaderboardEntry]
