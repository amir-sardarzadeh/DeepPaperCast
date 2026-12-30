#!/usr/bin/env python3
"""Compatibility entry point for transcript-only generation."""

from podcast.cli import run

if __name__ == "__main__":
    raise SystemExit(run(
        default_pdf="Channel_Parameter_Estimation_and_Localization_for_Near-field_XL-MIMO_Communications.pdf",
        default_company="Claude",
        default_model="claude-opus-4-7",
        transcript_only=True,
    ))
