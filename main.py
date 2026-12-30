#!/usr/bin/env python3
"""Compatibility entry point for the full podcast pipeline."""

from podcast.cli import run

if __name__ == "__main__":
    raise SystemExit(run())
