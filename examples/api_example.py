"""Example: Using the HTTP API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import json
import time
from jast.api import create_server
from jast.engine import InferenceEngine


def main() -> int:
    """Start the API server and make sample requests."""
    engine = InferenceEngine()
    server = create_server(engine, host="127.0.0.1", port=8080)

    print("Starting API server at http://127.0.0.1:8080")
    print("Endpoints: /health, /v1/models, /v1/completions")
    print()

    # Note: In a real scenario, you'd run the server in a separate thread
    # and make HTTP requests. This is just for demonstration.

    return 0


if __name__ == "__main__":
    sys.exit(main())
