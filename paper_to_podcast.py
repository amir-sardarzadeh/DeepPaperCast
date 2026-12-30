#!/usr/bin/env python3
"""Compatibility entry point for the alternate-provider workflow."""

from legacy.paper_to_podcast import main

if __name__ == "__main__":
    raise SystemExit(main())
