from __future__ import annotations

import json
from typing import Any


class MQTTDisplayAdapter:
    """Optional MQTT publisher; requires paho-mqtt and a reachable broker."""

    def __init__(self, host: str, port: int = 1883, topic: str = "parksense/parking") -> None:
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install paho-mqtt to enable the MQTT adapter") from exc
        self.topic = topic
        self.client = mqtt.Client()
        self.client.connect(host, port, keepalive=30)
        self.client.loop_start()

    def publish(self, parking_state: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "available": int(parking_state.get("free", 0)),
            "total": int(parking_state.get("total", 0)),
            "slots": [{"id": s.get("id"), "status": s.get("status")} for s in parking_state.get("slots", [])],
        }
        info = self.client.publish(self.topic, json.dumps(payload), qos=0, retain=True)
        return {"published": info.rc == 0, "transport": "mqtt", "topic": self.topic}

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()
