#!/usr/bin/env python3
"""Rebuild an episode from its saved voice segments."""

import argparse
import logging
import sys
from pathlib import Path

from podcast.tts_audio import TTSAudioError, stitch_saved_segments


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments-dir", type=Path, required=True, help="Path to the voice_segments folder")
    parser.add_argument("--output", type=Path, help="MP3 output path")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s", stream=sys.stdout)
    logger = logging.getLogger("stitch_audio")
    segments_dir = args.segments_dir.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else segments_dir / "stitched_podcast.mp3"
    try:
        stitch_saved_segments(segments_dir=segments_dir, output_path=output, logger=logger)
        return 0
    except (TTSAudioError, OSError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
