"""KV cache implementations for Jast."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class KVCache:
    """Simple KV cache storing past key/value tensors per layer.

    MVP stores Python lists. Future versions will use NumPy arrays or
    C++ tensors for performance.
    """

    layers: dict[int, dict[str, list[list[float]]]] = field(default_factory=dict)
    max_length: int = 4096

    def get(self, layer_idx: int, key: str) -> list[list[float]] | None:
        """Get cached tensor for a layer and key ('k' or 'v')."""
        layer = self.layers.get(layer_idx)
        if layer is None:
            return None
        return layer.get(key)

    def set(self, layer_idx: int, key: str, value: list[list[float]]) -> None:
        """Set cached tensor for a layer and key."""
        if layer_idx not in self.layers:
            self.layers[layer_idx] = {}
        self.layers[layer_idx][key] = value

    def append(self, layer_idx: int, key: str, value: list[float]) -> None:
        """Append a new token's key/value to the cache."""
        existing = self.get(layer_idx, key)
        if existing is None:
            existing = []
        existing.append(value)
        self.set(layer_idx, key, existing)

    def clear(self) -> None:
        """Clear all cached tensors."""
        self.layers.clear()

    def __len__(self) -> int:
        """Return number of cached tokens (approximate)."""
        if not self.layers:
            return 0
        first_layer = next(iter(self.layers.values()))
        if not first_layer:
            return 0
        first_key = next(iter(first_layer.values()))
        return len(first_key) if first_key else 0
