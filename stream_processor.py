#!/usr/bin/env python3
"""
Entry point for live stream processing.
Runs detection, tracking, and visualization on live video streams.
"""
import sys
from pathlib import Path

# Add src to path so we can import from src
sys.path.insert(0, str(Path(__file__).parent / "src"))

from processors.stream_processor import main

if __name__ == "__main__":
    main()
