"""Configuration management for Jast."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class JastConfig:
    """Configuration for Jast engine."""

    model_path: str = ""
    max_tokens: int = 128
    temperature: float = 0.7
    top_k: int = 40
    host: str = "127.0.0.1"
    port: int = 8080
    log_level: str = "INFO"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "JastConfig":
        """Load configuration from JSON file."""
        path = Path(path)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        known = {k: v for k, v in data.items() if k in known_fields}
        extra = {k: v for k, v in data.items() if k not in known_fields}
        return cls(**known, extra=extra)

    def to_file(self, path: str | Path) -> None:
        """Save configuration to JSON file."""
        path = Path(path)
        data = {
            "model_path": self.model_path,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "host": self.host,
            "port": self.port,
            "log_level": self.log_level,
            **self.extra,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
