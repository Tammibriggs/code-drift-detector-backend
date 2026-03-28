"""
Application configuration loaded from environment variables.
Uses pydantic-settings for type-safe, validated config.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """All environment variables used by the fluentdocs-agent."""

    # Environment
    env: str = Field(default="development", alias="ENV")

    # MongoDB
    mongodb_uri: str = Field(..., alias="MONGODB_URI")
    mongodb_db_name: str = Field(default="fluentdocs", alias="MONGODB_DB_NAME")

    # Frontend URL (for CORS)
    frontend_url: str = Field(default="http://localhost:3000", alias="FRONTEND_URL")

    # Server
    port: int = Field(default=3001, alias="PORT")
    host: str = Field(default="0.0.0.0", alias="HOST")

    # GitHub App credentials
    github_app_id: str = Field(..., alias="GITHUB_APP_ID")
    github_private_key: str = Field(..., alias="GITHUB_PRIVATE_KEY")

    # LLM config
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",  # Ignore extra env vars like QSTASH keys
    }


# Singleton instance — import this everywhere
settings = Settings()
