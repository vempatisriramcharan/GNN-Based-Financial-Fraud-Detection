"""
GraphShield Model Loader & Service Wrapper
==========================================
Unified interface linking the trained PyTorch Geometric checkpoints
with the asynchronous backend runtime.
"""

import os
import sys

# Ensure repository root is in sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from graphshield.backend.server import (
    STATE,
    MODELS_CATALOG,
    is_torch_available,
    load_benchmark_metrics,
    create_app,
    run_server
)

app = create_app

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    run_server(port)
