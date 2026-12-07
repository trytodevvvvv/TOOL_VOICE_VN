#!/usr/bin/env python3
"""
VieNeu-TTS Studio MCP (Model Context Protocol) Server CLI Runner.
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from vieneu_studio.mcp.server import main

if __name__ == "__main__":
    main()
