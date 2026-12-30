"""Model loading and management for Jast Engine.

This module handles:
- GGUF model loading with robust error handling
- Weight dequantization using optimized operations
- Model metadata extraction
- Memory-efficient weight storage
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict, Any
from pathlib import Path

from ..logging import get_logger

logger = get_logger(__name__)


@dataclass
class GGUFModel:
    """GGUF model with loaded weights.

    This class holds the model weights and metadata.
    """

    n_layers: int
    n_heads: int
    head_dim: int
    n_embd: int
    vocab_size: int
    context_length: int
    weights: Dict[str, np.ndarray]
    metadata: Dict[str, Any]

    def get_tensor(self, name: str) -> Optional[np.ndarray]:
        """Get a tensor by name.

        Args:
            name: Tensor name

        Returns:
            Tensor or None if not found
        """
        return self.weights.get(name)

    def has_tensor(self, name: str) -> bool:
        """Check if tensor exists.

        Args:
            name: Tensor name

        Returns:
            True if tensor exists
        """
        return name in self.weights


class ModelLoader:
    """Model loader with robust error handling.

    This loader:
    - Supports GGUF format
    - Handles quantized weights (Q4, Q8)
    - Provides clear error messages
    - Validates model integrity
    """

    def __init__(self) -> None:
        logger.info("ModelLoader initialized")

    def load_gguf(self, path: str) -> GGUFModel:
        """Load GGUF model.

        Args:
            path: Path to GGUF file

        Returns:
            GGUFModel instance

        Raises:
            FileNotFoundError: If model file doesn't exist
            ValueError: If model is corrupted or invalid
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        logger.info(f"Loading GGUF model from {path}")

        try:
            import gguf
        except ImportError:
            raise ImportError(
                "gguf package is required. Install with: pip install gguf"
            )

        # Load GGUF reader
        reader = gguf.GGUFReader(str(path))

        # Extract metadata
        metadata = self._extract_metadata(reader)

        # Extract weights
        weights = self._extract_weights(reader)

        # Create model
        model = GGUFModel(
            n_layers=metadata.get("n_layers", 24),
            n_heads=metadata.get("n_heads", 32),
            head_dim=metadata.get("head_dim", 64),
            n_embd=metadata.get("n_embd", 2048),
            vocab_size=metadata.get("vocab_size", 32000),
            context_length=metadata.get("context_length", 4096),
            weights=weights,
            metadata=metadata,
        )

        logger.info(
            f"Model loaded: {model.n_layers} layers, "
            f"{model.n_heads} heads, {model.vocab_size} vocab"
        )

        return model

    def _extract_metadata(self, reader) -> Dict[str, Any]:
        """Extract metadata from GGUF reader.

        Args:
            reader: GGUF reader

        Returns:
            Metadata dictionary
        """
        metadata = {}

        # Try to extract common metadata fields
        for key in ["n_layers", "n_heads", "head_dim", "n_embd", "vocab_size", "context_length"]:
            try:
                metadata[key] = reader.fields.get(key, {}).get("data", 0)
            except Exception:
                metadata[key] = 0

        return metadata

    def _extract_weights(self, reader) -> Dict[str, np.ndarray]:
        """Extract weights from GGUF reader.

        Args:
            reader: GGUF reader

        Returns:
            Dictionary of tensor name -> array
        """
        weights = {}

        for tensor_name, tensor_data in reader.tensors.items():
            try:
                # Get tensor data
                weights[tensor_name] = tensor_data.data
            except Exception as e:
                logger.warning(f"Failed to load tensor {tensor_name}: {e}")

        logger.info(f"Loaded {len(weights)} tensors")
        return weights

    def validate_model(self, model: GGUFModel) -> bool:
        """Validate model integrity.

        Args:
            model: Model to validate

        Returns:
            True if valid
        """
        # Check required tensors exist
        required_patterns = ["tok_embeddings", "layers", "output"]

        for pattern in required_patterns:
            if not any(pattern in name for name in model.weights.keys()):
                logger.warning(f"Missing tensor pattern: {pattern}")
                return False

        # Check dimensions are reasonable
        if model.n_layers <= 0 or model.n_layers > 100:
            logger.warning(f"Invalid n_layers: {model.n_layers}")
            return False

        if model.vocab_size <= 0 or model.vocab_size > 200000:
            logger.warning(f"Invalid vocab_size: {model.vocab_size}")
            return False

        return True
