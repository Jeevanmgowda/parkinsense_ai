from __future__ import annotations

from typing import Any


class DisplayManager:
    """Fan out parking state to optional external display adapters."""

    def __init__(self, adapters: list[Any] | None = None) -> None:
        self.adapters = adapters or []

    def publish(self, parking_state: dict[str, Any]) -> list[dict[str, Any]]:
        results = []
        for adapter in self.adapters:
            results.append(adapter.publish(parking_state))
        return results
