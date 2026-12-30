#!/usr/bin/env python3
"""Command-line workflow for writing or rendering a research podcast."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Sequence

from .dialogue import parse_turns
from .emotion import EmotionError, add_emotion_tags_to_dialogue
from .llm_writer import (
    LLMWriterError,
    choose_paper_name,
    estimate_tokens_from_text,
    extract_pdf_text,
    generate_dialogue_file_from_text,
    load_api_keys,
    sanitize_name,
    save_dialogue_text,
)
from .paths import PROJECT_ROOT, find_key_file, find_paper, lock_episode
from .prompts import HIGH_ACTS
from .tts_audio import TTSAudioError, synthesize_audio_from_dialogue

# Model limits used for budgeting. Explicit model IDs and budget overrides are still accepted.
MODEL_LIMITS = {
    "claude-opus-4-7": (1_000_000, 128_000, True),
    "claude-opus-4-6": (200_000, 128_000, True),
    "claude-sonnet-4-6": (1_000_000, 64_000, True),
    "claude-3-7-sonnet-latest": (200_000, 128_000, True),
    "gpt-5.5": (1_050_000, 128_000, True),
    "gpt-4o": (128_000, 16_384, False),
    "gpt-4o-latest": (128_000, 16_384, False),
}
DETAIL_SETTINGS = {
    "Default": (8, 24, 12_000),
    "Medium": (18, 42, 24_000),
    "High": (48, 96, 105_000),
}
SPOKEN_WORDS_PER_MINUTE = 170
VOICE_DEFAULTS = {
    "grok": ("grok-tts", "ara", "eve"),
    "openai": ("gpt-4o-mini-tts", "echo", "nova"),
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write or render a two-host research podcast.")
    parser.add_argument("--pdf", help="Source PDF path or a filename from papers/.")
    parser.add_argument("--transcript", type=Path, help="Render an existing Host A / Host B transcript.")
    parser.add_argument("--episode-name", help="Override the output folder and file names.")
    parser.add_argument("--detail-level", choices=DETAIL_SETTINGS, default="High")
    parser.add_argument("--company", help="OpenAI or Claude")
    parser.add_argument("--model", help="Writer model ID")
    parser.add_argument("--api-writer-file", "--api-file", help="Writer credentials file")
    parser.add_argument("--api-emotion-file", default="apit.txt", help="Anthropic credentials for emotion tagging")
    parser.add_argument("--api-voice-file", default="apiv.txt", help="OpenAI voice credentials")
    parser.add_argument("--api-grok-file", default="xapi.txt", help="Grok voice credentials")
    parser.add_argument("--final-root", type=Path, default=Path("Final"), help="Episode output folder")
    parser.add_argument("--llm-base-url", help="Optional OpenAI-compatible base URL")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--minutes", type=int, help="Target minutes for a generated script (High defaults to 48)")
    parser.add_argument("--dialogue-turns", type=int, help="Approximate turn count within the target duration")
    parser.add_argument("--max-input-chars", type=int, default=300000)
    parser.add_argument("--chunk-size", type=int, default=12000)
    parser.add_argument("--max-output-tokens", type=int, help="Total writer output budget")
    parser.add_argument("--thinking-budget", type=int, help="Writer thinking budget. Use 0 to disable.")
    parser.add_argument("--tts-provider", help="OpenAI or Grok/xAI")
    parser.add_argument("--tts-model", help="OpenAI speech model ID")
    parser.add_argument("--tts-language", default="en", help="Grok speech language, e.g. en or auto")
    parser.add_argument("--host-a-voice", help="Provider-specific voice for Host A")
    parser.add_argument("--host-b-voice", help="Provider-specific voice for Host B")
    parser.add_argument("--tts-workers", type=int, default=4, help="Maximum concurrent voice requests")
    parser.add_argument("--emotion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--emotion-model", default="claude-sonnet-4-6")
    parser.add_argument("--emotion-thinking-budget", type=int, default=2048)
    parser.add_argument("--skip-tts", action="store_true", help="Save only the transcript")
    args = parser.parse_args(argv)
    for field, minimum in (
        ("minutes", 3), ("dialogue_turns", 4), ("max_output_tokens", 768), ("thinking_budget", 0), ("tts_workers", 1)
    ):
        value = getattr(args, field)
        if value is not None and value < minimum:
            parser.error(f"--{field.replace('_', '-')} must be at least {minimum}")
    return args


def _writer_provider(company: str) -> str:
    value = company.strip().lower()
    if any(alias in value for alias in ("anthropic", "claude")):
        return "anthropic"
    if any(alias in value for alias in ("openai", "gpt", "chatgpt")):
        return "openai"
    raise ValueError("Company must be OpenAI or Claude.")


def _voice_provider(raw: str) -> str:
    value = raw.strip().lower()
    if value in {"grok", "xai", "x.ai"}:
        return "grok"
    if value in {"openai", "gpt", "chatgpt"}:
        return "openai"
    raise ValueError("TTS provider must be OpenAI or Grok.")


def _normalize_model(provider: str, model: str) -> str:
    normalized = model.strip().lower()
    if provider == "anthropic":
        if normalized in {"opus 4.7", "claude opus 4.7", "claude-opus-4.7"}:
            return "claude-opus-4-7"
        if normalized in {"opus", "opus 4.6", "claude opus", "claude-opus"}:
            return "claude-opus-4-6"
        if normalized in {"sonnet", "claude sonnet", "claude-sonnet"}:
            return "claude-3-7-sonnet-latest"
    if provider == "openai" and normalized in {"5.5", "gpt 5.5", "gpt-5.5", "openai 5.5", "open ai 5.5"}:
        return "gpt-5.5"
    return model.strip()


def _console_logger() -> logging.Logger:
    logger = logging.getLogger("podcast")
    logger.setLevel(logging.DEBUG)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = False
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    logger.addHandler(handler)
    return logger


def _write_episode(
    *, args: argparse.Namespace, paper_name: str, paper_text: str, paper_dir: Path,
    company: str, default_model: str | None, logger: logging.Logger,
) -> Path:
    provider = _writer_provider(company)
    model = _normalize_model(provider, args.model or default_model or (
        "claude-opus-4-7" if provider == "anthropic" else "gpt-5.5"
    ))
    default_key_file = "apit.txt" if provider == "anthropic" else "apiv.txt"
    api_keys = load_api_keys(find_key_file(args.api_writer_file or default_key_file))
    fallback = (200_000, 128_000, True) if provider == "anthropic" else (128_000, 16_384, False)
    profile_id = "gpt-5.5" if model.startswith("gpt-5.5-") else model.lower()
    context_window, output_cap, supports_thinking = MODEL_LIMITS.get(profile_id, fallback)
    default_minutes, default_turns, default_output = DETAIL_SETTINGS[args.detail_level]
    minutes = args.minutes or default_minutes
    word_target = minutes * SPOKEN_WORDS_PER_MINUTE
    max_input_chars = max(5000, args.max_input_chars)
    input_tokens = estimate_tokens_from_text(paper_text[:max_input_chars], model)
    section_count = len(HIGH_ACTS) if args.detail_level == "High" else 1
    continuity_tokens = round(word_target * 1.6) if section_count > 1 else 0
    available = max(768, context_window - input_tokens - continuity_tokens - max(1500, context_window // 30))
    max_output = min(args.max_output_tokens or default_output, section_count * min(output_cap, available))
    thinking = args.thinking_budget
    if thinking is None:
        thinking = max_output // 2 if supports_thinking else 0

    logger.info(
        "Writer model %s, detail %s, target %d minutes (%d words), output budget %d.",
        model, args.detail_level, minutes, word_target, max_output,
    )
    return generate_dialogue_file_from_text(
        paper_name=paper_name,
        paper_text=paper_text,
        output_dir=paper_dir,
        api_keys=api_keys,
        llm_provider=provider,
        llm_model=model,
        llm_base_url=args.llm_base_url,
        detail_level=args.detail_level,
        max_output_tokens=max_output,
        thinking_budget_tokens=thinking,
        dialogue_turns=args.dialogue_turns or max(4, round(default_turns * minutes / default_minutes)),
        temperature=args.temperature,
        max_input_chars=max_input_chars,
        chunk_size=max(2000, args.chunk_size),
        logger=logger,
        word_target=word_target,
    )


def _render_episode(
    args: argparse.Namespace, dialogue: Path, default_tts_provider: str, logger: logging.Logger
) -> Path:
    tts_provider = _voice_provider(args.tts_provider or default_tts_provider)
    model, voice_a, voice_b = VOICE_DEFAULTS[tts_provider]
    voice_file = find_key_file(args.api_voice_file)
    if tts_provider == "grok":
        grok_file = find_key_file(args.api_grok_file)
        voice_file = grok_file if grok_file.is_file() or not voice_file.is_file() else voice_file
    voice_keys = load_api_keys(voice_file)

    speech_script = dialogue
    if args.emotion and tts_provider == "grok":
        try:
            speech_script = add_emotion_tags_to_dialogue(
                dialogue_path=dialogue,
                output_dir=dialogue.parent,
                api_keys=load_api_keys(find_key_file(args.api_emotion_file)),
                logger=logger,
                model=args.emotion_model,
                thinking_budget_tokens=max(0, args.emotion_thinking_budget),
            )
        except (EmotionError, LLMWriterError) as exc:
            logger.warning("Emotion tagging unavailable. Rendering the plain transcript. %s", exc)

    return synthesize_audio_from_dialogue(
        dialogue_path=speech_script,
        api_keys=voice_keys,
        tts_provider=tts_provider,
        tts_model=args.tts_model or model,
        host_a_voice=args.host_a_voice or voice_a,
        host_b_voice=args.host_b_voice or voice_b,
        tts_language=args.tts_language,
        output_dir=dialogue.parent,
        output_name=dialogue.stem,
        max_workers=args.tts_workers,
        logger=logger,
    )


def run(
    argv: Sequence[str] | None = None,
    *,
    default_pdf: str = "1.pdf",
    default_company: str = "OpenAI",
    default_model: str | None = None,
    default_tts_provider: str = "grok",
    transcript_only: bool = False,
) -> int:
    args = parse_args(argv)
    logger = _console_logger()
    try:
        if args.transcript:
            source_dialogue = args.transcript.expanduser().resolve()
            turns = parse_turns(source_dialogue.read_text(encoding="utf-8-sig"))
            default_name = source_dialogue.stem
            pdf_path = find_paper(args.pdf) if args.pdf else None
        else:
            pdf_path = find_paper(args.pdf or default_pdf)
            title, paper_text = extract_pdf_text(pdf_path, logger)
            default_name = choose_paper_name(pdf_path, title, paper_text)

        paper_name = sanitize_name(args.episode_name or default_name)
        paper_dir = (PROJECT_ROOT / args.final_root.expanduser() / paper_name).resolve()
        paper_dir.mkdir(parents=True, exist_ok=True)
        with lock_episode(paper_dir):
            file_handler = logging.FileHandler(paper_dir / "processing.log", encoding="utf-8")
            file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            logger.addHandler(file_handler)
            logger.info("Episode folder %s", paper_dir)

            if pdf_path:
                copied_pdf = paper_dir / pdf_path.name
                if copied_pdf.resolve() != pdf_path.resolve():
                    shutil.copy2(pdf_path, copied_pdf)

            if args.transcript:
                dialogue = save_dialogue_text(
                    dialogue_text="\n".join(turn.as_line() for turn in turns),
                    output_dir=paper_dir,
                    paper_name=paper_name,
                )
            else:
                dialogue = _write_episode(
                    args=args, paper_name=paper_name, paper_text=paper_text, paper_dir=paper_dir,
                    company=args.company or default_company,
                    default_model=None if args.company else default_model, logger=logger,
                )

            logger.info("Transcript %s", dialogue)
            if not (args.skip_tts or transcript_only):
                audio = _render_episode(args, dialogue, default_tts_provider, logger)
                logger.info("Podcast MP3 %s", audio)
        return 0
    except (LLMWriterError, TTSAudioError, OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
