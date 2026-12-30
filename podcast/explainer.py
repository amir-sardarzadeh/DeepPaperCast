#!/usr/bin/env python3
"""Write and compile a LaTeX teaching document from a paper."""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

from .llm_writer import (
    LLMWriterError,
    build_llm_client,
    estimate_tokens_from_text,
    extract_pdf_text,
    load_api_keys,
    sanitize_name,
)
from .paths import PROJECT_ROOT, find_key_file, find_paper

# Quick-start config (edit then run: python latex.py)
DETAIL_LEVEL = "High"
Company = "Claude"
Model = "claude-opus-4-7"
API_FILE = "apit.txt"
FINAL_ROOT = "Final"
File = "3.pdf"

SUPPORTED_MODELS = {
    "claude-opus-4-7": {"provider": "anthropic", "max_context_tokens": 1_000_000, "max_output_tokens": 128_000, "supports_extended_thinking": True},
    "claude-3-7-sonnet-latest": {"provider": "anthropic", "max_context_tokens": 200_000, "max_output_tokens": 128_000, "supports_extended_thinking": True},
    "claude-opus-4-6": {"provider": "anthropic", "max_context_tokens": 200_000, "max_output_tokens": 128_000, "supports_extended_thinking": True},
    "claude-sonnet-4-6": {"provider": "anthropic", "max_context_tokens": 1_000_000, "max_output_tokens": 64_000, "supports_extended_thinking": True},
    "gpt-4o": {"provider": "openai", "max_context_tokens": 128_000, "max_output_tokens": 16384, "supports_extended_thinking": False},
    "gpt-4o-latest": {"provider": "openai", "max_context_tokens": 128_000, "max_output_tokens": 16384, "supports_extended_thinking": False},
}

LATEX_SYSTEM_PROMPT = r"""You are an expert technical educator.
Write a highly comprehensive explanation of the provided academic paper for a third-year undergraduate engineering or science student.

Requirements:
- Teach background concepts before introducing the paper's novelty.
- Explain methodology step-by-step with intuition and rigor.
- Explain key equations clearly, defining symbols and interpreting the math.
- Include limitations and practical implications.
- Output ONLY valid standalone LaTeX code, including:
  - \documentclass{article}
  - required packages (at least amsmath, amssymb, geometry, hyperref)
  - \begin{document} ... \end{document}
- Do not include markdown fences or any non-LaTeX text.
"""

class LatexError(RuntimeError):
    """Raised for LaTeX pipeline failures."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LaTeX explanation PDF from a paper PDF.")
    parser.add_argument("--pdf", default=File, help="Input PDF path")
    parser.add_argument("--detail-level", choices=["Default", "High"], default=DETAIL_LEVEL)
    parser.add_argument("--company", default=Company)
    parser.add_argument("--model", default=Model)
    parser.add_argument("--api-file", default=API_FILE)
    parser.add_argument("--final-root", default=FINAL_ROOT)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--thinking-budget", type=int, default=None)
    return parser.parse_args()


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("latex")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setLevel(logging.INFO)
    stream.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def _resolve_provider(company: str) -> str:
    value = (company or "").strip().lower()
    if "claude" in value or "anthropic" in value:
        return "anthropic"
    if "openai" in value or "gpt" in value or "chatgpt" in value:
        return "openai"
    raise LatexError("Company must be OpenAI or Claude.")


def _normalize_model_for_provider(provider: str, model: str) -> str:
    m = (model or "").strip()
    lowered = m.lower()
    if provider == "anthropic":
        if lowered in {"opus 4.7", "claude opus 4.7", "claude-opus-4.7"}:
            return "claude-opus-4-7"
        if lowered in {"opus", "opus 4.6", "claude opus", "claude-opus"}:
            return "claude-opus-4-6"
        if lowered in {"sonnet", "claude sonnet", "claude-sonnet"}:
            return "claude-3-7-sonnet-latest"
    return m


def _lookup_model_profile(model_name: str, provider: str) -> Dict[str, object]:
    for key, value in SUPPORTED_MODELS.items():
        if key.lower() == model_name.lower():
            return value
    return {
        "provider": provider,
        "max_context_tokens": 200_000 if provider == "anthropic" else 128_000,
        "max_output_tokens": 128_000 if provider == "anthropic" else 16_384,
        "supports_extended_thinking": provider == "anthropic",
    }


def calculate_dynamic_budgets(input_tokens: int, context_window: int, detail_level: str, supports_thinking: bool) -> tuple[int, int]:
    safety_margin = max(1500, int(context_window * 0.03))
    available = max(1024, context_window - input_tokens - safety_margin)
    if detail_level.lower() == "high":
        max_output = available
        thinking = available if supports_thinking else 0
    else:
        max_output = max(1024, min(8192, available))
        thinking = min(max_output // 2, 8000) if supports_thinking else 0
    return max_output, thinking


def compile_latex(tex_path: Path, logger: logging.Logger) -> Path:
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise LatexError("pdflatex not found in PATH. Install MiKTeX, TeX Live, or MacTeX.")

    cmd = [
        pdflatex,
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-output-directory",
        str(tex_path.parent),
        str(tex_path),
    ]
    logger.info("Running pdflatex...")
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        logger.error("pdflatex stdout:\n%s", result.stdout.strip())
        logger.error("pdflatex stderr:\n%s", result.stderr.strip())
        raise LatexError("LaTeX compilation failed. Check processing.log.")

    pdf_path = tex_path.with_suffix(".pdf")
    if not pdf_path.exists():
        raise LatexError("pdflatex finished but no PDF was produced.")
    return pdf_path


def run() -> int:
    args = parse_args()
    logger = None
    try:
        pdf_path = find_paper(args.pdf)

        provider = _resolve_provider(args.company)
        model = _normalize_model_for_provider(provider, args.model)

        boot_logger = logging.getLogger("latex_boot")
        boot_logger.setLevel(logging.INFO)
        boot_logger.handlers.clear()
        boot_logger.addHandler(logging.StreamHandler(sys.stdout))

        _, text = extract_pdf_text(pdf_path, boot_logger)
        # For this utility, always use the source PDF filename as the folder/file base.
        paper_name = sanitize_name(pdf_path.stem)

        final_root = Path(args.final_root).expanduser()
        if not final_root.is_absolute():
            final_root = (PROJECT_ROOT / final_root).resolve()
        paper_dir = final_root / paper_name
        paper_dir.mkdir(parents=True, exist_ok=True)

        logger = setup_logger(paper_dir / "processing.log")
        logger.info("LaTeX run started for paper: %s", paper_name)

        copied_pdf = paper_dir / pdf_path.name
        if copied_pdf.resolve() != pdf_path.resolve():
            shutil.copy2(pdf_path, copied_pdf)

        api_keys = load_api_keys(find_key_file(args.api_file))
        profile = _lookup_model_profile(model, provider)

        input_tokens = estimate_tokens_from_text(text, model)
        max_output, thinking = calculate_dynamic_budgets(
            input_tokens=input_tokens,
            context_window=int(profile["max_context_tokens"]),
            detail_level=args.detail_level,
            supports_thinking=bool(profile["supports_extended_thinking"]),
        )
        if args.max_output_tokens is not None:
            max_output = int(args.max_output_tokens)
        if args.thinking_budget is not None:
            thinking = int(args.thinking_budget)
        model_output_cap = int(profile["max_output_tokens"])
        if max_output > model_output_cap:
            logger.warning(
                "Clamping max_output_tokens from %d to model cap %d for %s.",
                max_output,
                model_output_cap,
                model,
            )
        max_output = max(256, min(max_output, model_output_cap))
        if thinking > max_output:
            logger.warning(
                "Clamping thinking_budget from %d to %d to fit max_output_tokens.",
                thinking,
                max_output,
            )
        thinking = max(0, min(thinking, max_output))
        if provider != "anthropic":
            thinking = 0

        user_prompt = (
            f"Paper title: {paper_name}\n\n"
            "Write a complete LaTeX teaching document for this paper.\n\n"
            "Paper content:\n"
            f"{text}"
        )

        client = build_llm_client(
            provider=provider,
            model=model,
            api_keys=api_keys,
            llm_base_url=args.llm_base_url,
            logger=logger,
        )
        latex_code = client.generate_text(
            system_prompt=LATEX_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=float(args.temperature),
            max_output_tokens=max(256, int(max_output)),
            thinking_budget_tokens=max(0, int(thinking)),
            enable_extended_thinking=(provider == "anthropic" and thinking > 0),
        )

        tex_path = paper_dir / f"{paper_name}_explained.tex"
        tex_path.write_text(latex_code.strip() + "\n", encoding="utf-8")
        logger.info("Saved tex file: %s", tex_path)

        pdf_out = compile_latex(tex_path, logger)
        logger.info("Compiled PDF: %s", pdf_out)
        return 0

    except (LatexError, LLMWriterError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}")
        return 1
    finally:
        if logger is not None:
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()


if __name__ == "__main__":
    raise SystemExit(run())
