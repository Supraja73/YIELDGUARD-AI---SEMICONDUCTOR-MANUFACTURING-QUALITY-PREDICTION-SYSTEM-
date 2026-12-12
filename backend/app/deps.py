from __future__ import annotations

from fastapi import Request

from .config import Settings
from .services.registry import ModelRegistry


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def settings_dep(request: Request) -> Settings:
    """Settings belong to the app instance, so tests and multiple apps can differ."""
    return request.app.state.settings
