#!/usr/bin/env python3
"""LLM + PDF utilities for dialogue and explanation generation."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Iterable, List, Optional

from .dialogue import DialogueFormatError, parse_turns
from .prompts import CHUNK_SUMMARY_SYSTEM_PROMPT, DEFAULT_FOCUS, EPISODE_STYLE, HIGH_ACTS, MEDIUM_FOCUS

INVALID_FILENAME_CHARS = re.compile(r"[<>:\"/\\|?*\x00-\x1F]")
ANTHROPIC_STREAMING_MAX_TOKENS_THRESHOLD = 21333


class LLMWriterError(RuntimeError):
    """Raised when PDF parsing or LLM generation fails."""


def load_api_keys(api_file: Path) -> Dict[str, str]:
    """Read provider keys from the environment and a local KEY=VALUE file."""
    keys = {
        name: value
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "GROK_API_KEY")
        if (value := os.environ.get(name, "").strip())
    }
    if not api_file.is_file():
        if keys:
            return keys
        raise LLMWriterError(f"API key file not found: {api_file}")

    for line_no, raw_line in enumerate(api_file.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise LLMWriterError(f"Malformed line {line_no} in {api_file.name}")
        key, value = line.split("=", 1)
        key = key.strip().upper()
        value = value.strip()
        if not key or not value:
            raise LLMWriterError(f"Malformed line {line_no} in {api_file.name}")
        keys[key] = value
    return keys


def sanitize_name(name: str) -> str:
    """Sanitize string for filesystem-safe folder/file names."""
    cleaned = INVALID_FILENAME_CHARS.sub("_", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "paper"


def _label_pdf_pages(pages: Iterable[str]) -> str:
    return "\n\n".join(
        f"--- PDF page {number} ---\n{page.strip()}"
        for number, page in enumerate(pages, start=1)
        if page.strip()
    )


def extract_pdf_text(pdf_path: Path, logger: logging.Logger) -> tuple[Optional[str], str]:
    """Extract text with page boundaries and preserve table layout where possible."""
    if not pdf_path.is_file():
        raise LLMWriterError(f"PDF not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise LLMWriterError(f"Input is not a PDF: {pdf_path}")

    title: Optional[str] = None
    text = ""
    reader = None

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        if reader.metadata and getattr(reader.metadata, "title", None):
            title = str(reader.metadata.title).strip() or None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read PDF metadata with pypdf. %s", exc)

    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        try:
            result = subprocess.run(
                [pdftotext, "-layout", "-enc", "UTF-8", str(pdf_path), "-"],
                capture_output=True, check=True, timeout=90,
            )
            text = _label_pdf_pages(result.stdout.decode("utf-8").split("\f"))
            logger.info("Extracted %d characters with pdftotext.", len(text))
        except (subprocess.SubprocessError, OSError, UnicodeError) as exc:
            logger.warning("pdftotext extraction failed. %s", exc)

    if len(text) < 500 and reader is not None:
        try:
            candidate = _label_pdf_pages(
                page.extract_text(extraction_mode="layout") or "" for page in reader.pages
            )
            if len(candidate) > len(text):
                text = candidate
            logger.info("Extracted %d characters with pypdf.", len(candidate))
        except Exception as exc:  # noqa: BLE001
            logger.warning("pypdf extraction failed. %s", exc)

    if len(text) < 500:
        try:
            import pdfplumber

            logger.info("Falling back to pdfplumber extraction.")
            with pdfplumber.open(str(pdf_path)) as pdf:
                alt = _label_pdf_pages(page.extract_text() or "" for page in pdf.pages)
            if len(alt) > len(text):
                text = alt
            logger.info("pdfplumber extraction complete. chars=%d", len(text))
        except Exception as exc:  # noqa: BLE001
            logger.warning("pdfplumber extraction failed: %s", exc)

    if not text:
        raise LLMWriterError("Failed to extract readable text from PDF.")
    return title, text


def choose_paper_name(pdf_path: Path, extracted_title: Optional[str], text: str) -> str:
    """Choose paper title for file/folder naming."""
    if extracted_title:
        lowered = extracted_title.lower().strip()
        if lowered not in {"untitled", "document", "microsoft word -"}:
            return sanitize_name(extracted_title)

    for line in text.splitlines()[:40]:
        candidate = re.sub(r"\s+", " ", line).strip()
        if 20 <= len(candidate) <= 180 and not candidate.lower().startswith(("arxiv", "--- pdf page")):
            return sanitize_name(candidate)
    return sanitize_name(pdf_path.stem)


def estimate_tokens_from_text(text: str, model_name: str) -> int:
    """Estimate token count using tiktoken when available, with char fallback."""
    try:
        import tiktoken

        try:
            encoder = tiktoken.encoding_for_model(model_name)
        except Exception:  # noqa: BLE001
            encoder = tiktoken.get_encoding("cl100k_base")
        return len(encoder.encode(text))
    except Exception:  # noqa: BLE001
        return max(1, len(text) // 4)


class BaseLLMClient:
    """Base LLM client interface."""

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        thinking_budget_tokens: int,
        enable_extended_thinking: bool,
    ) -> str:
        """Generate text response."""
        raise NotImplementedError


class OpenAIResponsesClient(BaseLLMClient):
    """OpenAI Responses API wrapper."""

    def __init__(self, *, model: str, api_key: str, base_url: Optional[str], logger: logging.Logger) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMWriterError("Missing dependency 'openai'. Install requirements.txt.") from exc

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model
        self.logger = logger

    def _supports_xhigh_reasoning(self) -> bool:
        return self.model.lower() == "gpt-5.5" or self.model.lower().startswith("gpt-5.5-")

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        thinking_budget_tokens: int,
        enable_extended_thinking: bool,
    ) -> str:
        payload = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": max_output_tokens,
        }
        if enable_extended_thinking and thinking_budget_tokens > 0 and self._supports_xhigh_reasoning():
            payload["reasoning"] = {"effort": "xhigh"}
        else:
            payload["temperature"] = temperature

        self.logger.info("Calling OpenAI Responses API. model=%s", self.model)
        try:
            response = self.client.responses.create(**payload)
        except Exception as exc:  # noqa: BLE001
            if "temperature" not in payload or "temperature" not in str(exc).lower():
                raise LLMWriterError(f"OpenAI API error: {exc}") from exc
            del payload["temperature"]
            try:
                response = self.client.responses.create(**payload)
            except Exception as retry_exc:
                raise LLMWriterError(f"OpenAI API error: {retry_exc}") from retry_exc

        if getattr(response, "status", None) == "incomplete":
            reason = getattr(getattr(response, "incomplete_details", None), "reason", "unknown")
            raise LLMWriterError(f"OpenAI returned an incomplete draft ({reason}).")
        text = getattr(response, "output_text", None)
        if text:
            return text.strip()
        recovered = _recover_openai_response_text(response)
        if recovered:
            return recovered.strip()
        raise LLMWriterError("OpenAI response did not contain readable text.")


class AnthropicMessagesClient(BaseLLMClient):
    """Anthropic Messages API wrapper with automatic streaming for large calls."""

    def __init__(self, *, model: str, api_key: str, logger: logging.Logger) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise LLMWriterError("Missing dependency 'anthropic'. Install requirements.txt.") from exc

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.logger = logger

    def _is_opus_4_7_model(self) -> bool:
        return "claude-opus-4-7" in self.model.lower()

    @staticmethod
    def _is_streaming_required_error(error_text: str) -> bool:
        return "streaming is required" in error_text.lower()

    @staticmethod
    def _extract_max_tokens_limit(error_text: str) -> Optional[int]:
        """
        Parse Anthropic max_tokens cap from errors like:
        "max_tokens: 168529 > 128000, which is the maximum allowed ..."
        """
        match = re.search(r"max_tokens:\s*\d+\s*>\s*(\d+)", error_text, flags=re.IGNORECASE)
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    @staticmethod
    def _is_thinking_budget_relation_error(error_text: str) -> bool:
        lowered = error_text.lower()
        return "max_tokens" in lowered and "thinking.budget_tokens" in lowered and "greater than" in lowered

    def _normalize_thinking_payload(self, payload: Dict[str, object]) -> None:
        """Ensure Anthropic thinking payload obeys budget constraints."""
        max_tokens = int(payload.get("max_tokens", 0) or 0)
        thinking_obj = payload.get("thinking")
        if not isinstance(thinking_obj, dict):
            return
        if str(thinking_obj.get("type", "")).lower() != "enabled":
            return

        budget = int(thinking_obj.get("budget_tokens", 0) or 0)
        if budget >= max_tokens:
            budget = max_tokens - 1
        if budget < 1024:
            payload.pop("thinking", None)
            return
        thinking_obj["budget_tokens"] = budget
        payload["thinking"] = thinking_obj

    def _apply_token_cap_from_error(self, payload: Dict[str, object], error_text: str) -> bool:
        """
        Apply automatic payload fixes from token-related API errors.
        Returns True if payload was changed.
        """
        changed = False
        cap = self._extract_max_tokens_limit(error_text)
        if cap and int(payload.get("max_tokens", 0) or 0) > cap:
            payload["max_tokens"] = cap
            changed = True

        if self._is_thinking_budget_relation_error(error_text):
            self._normalize_thinking_payload(payload)
            changed = True

        thinking_obj = payload.get("thinking")
        if isinstance(thinking_obj, dict):
            pre_budget = int(thinking_obj.get("budget_tokens", 0) or 0)
            self._normalize_thinking_payload(payload)
            post_obj = payload.get("thinking")
            post_budget = int(post_obj.get("budget_tokens", 0) or 0) if isinstance(post_obj, dict) else 0
            if pre_budget != post_budget:
                changed = True

        return changed

    def _send(self, payload: Dict[str, object], force_stream: bool = False) -> object:
        max_tokens = int(payload.get("max_tokens", 0) or 0)
        use_stream = force_stream or max_tokens >= ANTHROPIC_STREAMING_MAX_TOKENS_THRESHOLD
        if use_stream:
            self.logger.info("Using Anthropic streaming API. max_tokens=%d", max_tokens)
            with self.client.messages.stream(**payload) as stream:
                return stream.get_final_message()
        return self.client.messages.create(**payload)

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_output_tokens: int,
        thinking_budget_tokens: int,
        enable_extended_thinking: bool,
    ) -> str:
        max_output_tokens = max(256, int(max_output_tokens))
        thinking_budget_tokens = max(0, int(thinking_budget_tokens))
        if thinking_budget_tokens >= max_output_tokens:
            thinking_budget_tokens = max_output_tokens - 1
        if 0 < thinking_budget_tokens < 1024:
            thinking_budget_tokens = 0

        payload: Dict[str, object] = {
            "model": self.model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": max_output_tokens,
        }

        use_thinking = enable_extended_thinking and thinking_budget_tokens > 0
        if use_thinking:
            if self._is_opus_4_7_model():
                payload["thinking"] = {"type": "adaptive"}
                payload["output_config"] = {"effort": "xhigh"}
                if temperature != 1.0:
                    self.logger.warning(
                        "Ignoring temperature=%s for %s because non-default sampling params are unsupported.",
                        temperature,
                        self.model,
                    )
            else:
                payload["thinking"] = {"type": "enabled", "budget_tokens": int(thinking_budget_tokens)}
                if temperature != 1.0:
                    self.logger.warning(
                        "Ignoring temperature=%s because Anthropic thinking mode is incompatible with custom temperature.",
                        temperature,
                    )
        else:
            if self._is_opus_4_7_model():
                if temperature != 1.0:
                    self.logger.warning(
                        "Ignoring temperature=%s for %s because non-default sampling params are unsupported.",
                        temperature,
                        self.model,
                    )
            else:
                payload["temperature"] = temperature

        self.logger.info("Calling Anthropic Messages API. model=%s", self.model)
        try:
            message = self._send(payload)
        except Exception as exc:  # noqa: BLE001
            recovered = False
            error_text = str(exc)
            if self._apply_token_cap_from_error(payload, error_text):
                self.logger.warning(
                    "Anthropic request rejected by token constraints (%s). Retrying with max_tokens=%s%s.",
                    exc,
                    payload.get("max_tokens"),
                    f", thinking_budget={payload['thinking'].get('budget_tokens')}" if isinstance(payload.get("thinking"), dict) else "",
                )
                try:
                    message = self._send(payload)
                    recovered = True
                except Exception as adjusted_exc:  # noqa: BLE001
                    error_text = str(adjusted_exc)
                    exc = adjusted_exc

            if recovered:
                pass
            elif self._is_streaming_required_error(str(exc)):
                try:
                    message = self._send(payload, force_stream=True)
                except Exception as stream_exc:  # noqa: BLE001
                    raise LLMWriterError(f"Anthropic API error: {stream_exc}") from stream_exc
            elif "thinking" in payload:
                self.logger.warning("Anthropic thinking request failed (%s). Retrying without thinking.", exc)
                payload.pop("thinking", None)
                if not self._is_opus_4_7_model():
                    payload["temperature"] = temperature
                try:
                    message = self._send(payload)
                except Exception as retry_exc:  # noqa: BLE001
                    retry_text = str(retry_exc)
                    if self._is_streaming_required_error(retry_text):
                        try:
                            message = self._send(payload, force_stream=True)
                        except Exception as stream_retry_exc:  # noqa: BLE001
                            raise LLMWriterError(f"Anthropic API error: {stream_retry_exc}") from stream_retry_exc
                    elif self._apply_token_cap_from_error(payload, retry_text):
                        self.logger.warning(
                            "Anthropic non-thinking retry also exceeded token limit. Retrying with max_tokens=%s.",
                            payload.get("max_tokens"),
                        )
                        try:
                            message = self._send(payload)
                        except Exception as final_retry_exc:  # noqa: BLE001
                            raise LLMWriterError(f"Anthropic API error: {final_retry_exc}") from final_retry_exc
                    else:
                        raise LLMWriterError(f"Anthropic API error: {retry_exc}") from retry_exc
            else:
                raise LLMWriterError(f"Anthropic API error: {exc}") from exc

        text_blocks: List[str] = []
        for block in getattr(message, "content", []):
            if getattr(block, "type", None) == "text" and getattr(block, "text", None):
                text_blocks.append(block.text)
        if text_blocks:
            return "\n".join(text_blocks).strip()
        raise LLMWriterError("Anthropic response did not include readable text.")


def _recover_openai_response_text(response: object) -> str:
    """Recover text from lower-level OpenAI response structure."""
    parts: List[str] = []
    output = getattr(response, "output", None)
    if not output:
        return ""
    for item in output:
        if getattr(item, "type", None) == "message":
            for content in getattr(item, "content", []):
                ctype = getattr(content, "type", None)
                if ctype in {"output_text", "text"} and getattr(content, "text", None):
                    parts.append(content.text)
        elif getattr(item, "text", None):
            parts.append(item.text)
    return "\n".join(parts).strip()


def _get_api_key(api_keys: Dict[str, str], aliases: List[str]) -> str:
    for alias in aliases:
        value = api_keys.get(alias.upper(), "").strip()
        if value:
            return value
    raise LLMWriterError(f"Missing API key. Expected one of: {', '.join(aliases)}")


def build_llm_client(
    *,
    provider: str,
    model: str,
    api_keys: Dict[str, str],
    llm_base_url: Optional[str],
    logger: logging.Logger,
) -> BaseLLMClient:
    p = provider.lower()
    if p == "openai":
        return OpenAIResponsesClient(
            model=model,
            api_key=_get_api_key(api_keys, ["OPENAI_API_KEY", "OPENAI"]),
            base_url=llm_base_url,
            logger=logger,
        )
    if p == "anthropic":
        return AnthropicMessagesClient(
            model=model,
            api_key=_get_api_key(api_keys, ["ANTHROPIC_API_KEY", "ANTHROPIC"]),
            logger=logger,
        )
    raise LLMWriterError(f"Unsupported LLM provider: {provider}")


def _split_long_block(text: str, max_chars: int) -> List[str]:
    """Split long text preserving sentence boundaries when possible."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            words = sentence.split()
            bucket: List[str] = []
            size = 0
            for word in words:
                add = len(word) + (1 if bucket else 0)
                if size + add > max_chars and bucket:
                    chunks.append(" ".join(bucket))
                    bucket = [word]
                    size = len(word)
                else:
                    bucket.append(word)
                    size += add
            if bucket:
                chunks.append(" ".join(bucket))
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def maybe_summarize_long_text(
    *,
    llm_client: BaseLLMClient,
    text: str,
    max_input_chars: int,
    chunk_size: int,
    logger: logging.Logger,
) -> str:
    """Chunk-summarize very long text to avoid context overflow."""
    if len(text) <= max_input_chars:
        return text

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for para in paragraphs:
        if len(para) > chunk_size:
            if cur:
                chunks.append("\n\n".join(cur))
                cur = []
                cur_len = 0
            chunks.extend(_split_long_block(para, chunk_size))
            continue
        projected = cur_len + len(para) + 2
        if projected > chunk_size and cur:
            chunks.append("\n\n".join(cur))
            cur = []
            cur_len = 0
        cur.append(para)
        cur_len += len(para) + 2
    if cur:
        chunks.append("\n\n".join(cur))

    logger.info("Input text too long (%d chars). Summarizing %d chunks.", len(text), len(chunks))
    summaries: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        summary = llm_client.generate_text(
            system_prompt=CHUNK_SUMMARY_SYSTEM_PROMPT,
            user_prompt=f"Chunk {idx}/{len(chunks)}:\n\n{chunk}",
            temperature=0.2,
            max_output_tokens=1200,
            thinking_budget_tokens=0,
            enable_extended_thinking=False,
        )
        summaries.append(f"Chunk {idx}:\n{summary}")
    return "\n\n".join(summaries)


def _write_section(
    *,
    client: BaseLLMClient,
    paper_name: str,
    paper_text: str,
    focus: str,
    turn_target: int,
    word_target: int,
    max_output_tokens: int,
    thinking_budget_tokens: int,
    temperature: float,
    logger: logging.Logger,
    previous_lines: list[str],
) -> list[str]:
    minimum_words = word_target * 9 // 10
    prompt = (
        f"Paper title: {paper_name}\n"
        f"Target {word_target} spoken words in this section, with at least {minimum_words} spoken words "
        f"and about {turn_target} host turns. Use the available time to teach in detail.\n"
        f"\n{focus}\n"
    )
    if previous_lines:
        prior = "\n".join(previous_lines)
        prompt += f"\nEpisode so far. Continue from its final line without repeating covered material.\n{prior}\n"
    prompt += f"\nSTART OF PAPER MATERIAL\n{paper_text}\nEND OF PAPER MATERIAL"
    correction = ""
    for attempt in range(2):
        raw = client.generate_text(
            system_prompt=EPISODE_STYLE,
            user_prompt=prompt + correction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_budget_tokens=thinking_budget_tokens,
            enable_extended_thinking=(thinking_budget_tokens > 0),
        )
        try:
            turns = parse_turns(raw, strict=True)
            if len(turns) < max(4, turn_target // 2) or len({turn.speaker for turn in turns}) < 2:
                raise DialogueFormatError("The draft needs a complete exchange between both hosts.")
            words = sum(len(turn.text.split()) for turn in turns)
            if words < minimum_words:
                raise DialogueFormatError(f"The section has {words} spoken words. It needs at least {minimum_words}.")
            return [turn.as_line() for turn in turns]
        except DialogueFormatError as exc:
            if attempt:
                raise LLMWriterError(f"The writer returned invalid dialogue. {exc}") from exc
            logger.warning("Retrying the section. %s", exc)
            correction = (
                f"\nThe previous draft needs revision. {exc} Return the complete section. "
                "Use substantive examples or intermediate explanations to meet the requested length."
            )
    raise AssertionError("The writer retry loop must return or raise.")


def generate_dialogue_text(
    *,
    paper_name: str,
    paper_text: str,
    api_keys: Dict[str, str],
    llm_provider: str,
    llm_model: str,
    llm_base_url: Optional[str],
    detail_level: str,
    max_output_tokens: int,
    thinking_budget_tokens: int,
    dialogue_turns: int,
    temperature: float,
    max_input_chars: int,
    chunk_size: int,
    logger: logging.Logger,
    word_target: int | None = None,
) -> str:
    """Generate normalized Host A/B dialogue text."""
    detail = detail_level.strip().lower()
    if detail not in {"default", "medium", "high"}:
        raise LLMWriterError("DETAIL_LEVEL must be 'Default', 'Medium', or 'High'.")

    client = build_llm_client(
        provider=llm_provider,
        model=llm_model,
        api_keys=api_keys,
        llm_base_url=llm_base_url,
        logger=logger,
    )
    llm_input = maybe_summarize_long_text(
        llm_client=client,
        text=paper_text,
        max_input_chars=max_input_chars,
        chunk_size=chunk_size,
        logger=logger,
    )

    if detail == "high":
        sections = HIGH_ACTS
    else:
        sections = ((100, MEDIUM_FOCUS if detail == "medium" else DEFAULT_FOCUS),)

    per_section_output = max(256, int(max_output_tokens) // len(sections))
    per_section_thinking = min(
        int(thinking_budget_tokens) // len(sections),
        per_section_output - 2048,
    )
    if per_section_thinking < 1024:
        per_section_thinking = 0

    target_words = word_target if word_target is not None else dialogue_turns * 35
    lines: list[str] = []
    for index, (share, focus) in enumerate(sections, start=1):
        turn_target = max(4, round(dialogue_turns * share / 100))
        section_words = round(target_words * share / 100)
        logger.info("Writing section %d/%d with about %d words.", index, len(sections), section_words)
        section = _write_section(
            client=client,
            paper_name=paper_name,
            paper_text=llm_input,
            focus=focus,
            turn_target=turn_target,
            word_target=section_words,
            max_output_tokens=per_section_output,
            thinking_budget_tokens=per_section_thinking,
            temperature=temperature,
            logger=logger,
            previous_lines=lines,
        )
        logger.info("Section %d spans turns %d–%d.", index, len(lines) + 1, len(lines) + len(section))
        lines.extend(section)

    return "\n".join(lines)


def save_dialogue_text(*, dialogue_text: str, output_dir: Path, paper_name: str) -> Path:
    """Save generated dialogue text to output folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{paper_name}.txt"
    with TemporaryDirectory(prefix=".transcript-", dir=output_dir) as temp_dir:
        draft = Path(temp_dir) / "transcript.txt"
        draft.write_text(dialogue_text.rstrip() + "\n", encoding="utf-8")
        draft.replace(path)
    return path


def generate_dialogue_file_from_text(
    *,
    paper_name: str,
    paper_text: str,
    output_dir: Path,
    api_keys: Dict[str, str],
    llm_provider: str,
    llm_model: str,
    llm_base_url: Optional[str],
    detail_level: str,
    max_output_tokens: int,
    thinking_budget_tokens: int,
    dialogue_turns: int,
    temperature: float,
    max_input_chars: int,
    chunk_size: int,
    logger: logging.Logger,
    word_target: int | None = None,
) -> Path:
    """Generate and save dialogue file from already extracted paper text."""
    dialogue_text = generate_dialogue_text(
        paper_name=paper_name,
        paper_text=paper_text,
        api_keys=api_keys,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        detail_level=detail_level,
        max_output_tokens=max_output_tokens,
        thinking_budget_tokens=thinking_budget_tokens,
        dialogue_turns=dialogue_turns,
        temperature=temperature,
        max_input_chars=max_input_chars,
        chunk_size=chunk_size,
        logger=logger,
        word_target=word_target,
    )
    path = save_dialogue_text(dialogue_text=dialogue_text, output_dir=output_dir, paper_name=paper_name)
    logger.info("Dialogue file saved: %s", path)
    return path
