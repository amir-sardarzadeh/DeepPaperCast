#!/usr/bin/env python3
"""Compatibility entry point for the OpenAI writer and voice workflow."""

from podcast.cli import run

if __name__ == "__main__":
    raise SystemExit(run(
        default_pdf="PhyloTextDiff Text-Based Discrete Diffusion for Generative Phylogenetic Inference.pdf",
        default_model="gpt-5.4-pro",
        default_tts_provider="openai",
    ))
