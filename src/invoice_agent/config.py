"""Application settings, loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Runtime modes -----------------------------------------------------------------
    # "auto" uses Azure when credentials are present, otherwise the offline implementation.
    extractor_mode: Literal["auto", "azure", "offline"] = "auto"
    agent_mode: Literal["auto", "llm", "policy"] = "auto"
    erp_mode: Literal["memory", "http"] = "memory"
    erp_base_url: str = "http://localhost:8000/erp"
    seed_demo_data: bool = True
    demo_seed: int = 7  # matches the default seed of the synthetic generator

    # --- Azure OpenAI ------------------------------------------------------------------
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_openai_deployment: str = "gpt-4o"
    azure_openai_api_version: str = "2024-10-21"
    agent_max_iterations: int = Field(default=8, ge=1, le=50)
    agent_temperature: float = 0.0

    # --- Azure AI Document Intelligence -------------------------------------------------
    azure_di_endpoint: str | None = None
    azure_di_key: SecretStr | None = None
    azure_di_model_id: str = "prebuilt-invoice"

    # --- Match / routing policy ----------------------------------------------------------
    price_tolerance_pct: Decimal = Decimal("0.02")  # 2% unit-price variance allowed
    price_tolerance_abs: Decimal = Decimal("0.50")  # or 0.50 per unit, whichever is larger
    qty_tolerance_pct: Decimal = Decimal("0.00")  # invoiced qty may not exceed received qty
    total_tolerance_abs: Decimal = Decimal("1.00")  # header arithmetic rounding allowance
    high_value_threshold: Decimal = Decimal("25000")
    min_extraction_confidence: float = Field(default=0.70, ge=0.0, le=1.0)

    # --- Logging -----------------------------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True

    @property
    def azure_openai_configured(self) -> bool:
        return bool(self.azure_openai_endpoint and self.azure_openai_api_key)

    @property
    def azure_di_configured(self) -> bool:
        return bool(self.azure_di_endpoint and self.azure_di_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
