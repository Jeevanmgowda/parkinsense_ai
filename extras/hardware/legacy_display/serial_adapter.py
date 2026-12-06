from __future__ import annotations

import json
from typing import Any


class SerialDisplayAdapter:
    """Optional newline-delimited JSON serial adapter for an MCU/display bridge."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install pyserial to enable the serial display adapter") from exc
        self._serial = serial.Serial(port, baudrate=baudrate, timeout=timeout)

    def publish(self, parking_state: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "available": int(parking_state.get("free", 0)),
            "total": int(parking_state.get("total", 0)),
            "slots": [{"id": s.get("id"), "status": s.get("status")} for s in parking_state.get("slots", [])],
        }
        self._serial.write((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
        return {"published": True, "transport": "serial"}

    def close(self) -> None:
        self._serial.close()
