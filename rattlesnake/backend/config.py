"""Settings for RATTLESNAKE off-chain API."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file="../.env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    solana_rpc_url: str = "https://api.devnet.solana.com"
    solana_network: str = "devnet"
    program_id: str = "Ratt1eSnake1111111111111111111111111111111"
    treasury_wallet: str = ""
    usdc_mint: str = "4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU"

    api_host: str = "0.0.0.0"
    api_port: int = 8090
    cors_origins: str = "http://localhost:3000,http://localhost:8080,http://127.0.0.1:5500"
    database_url: str = "sqlite+aiosqlite:///./rattlesnake.db"

    admin_api_key: str = "change-me-in-production"
    max_score_per_submit: int = 999_999

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
