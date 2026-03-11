"""
Root entry point for Photo AI.
Run: uv run python main.py
  or: uv run python -m backend.main
"""
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from backend.main import main

if __name__ == "__main__":
    main()
