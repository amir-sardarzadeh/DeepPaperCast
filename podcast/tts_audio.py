"""Synthesize, cache, and master speech for a two-host episode."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, BinaryIO

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .dialogue import DialogueFormatError, DialogueTurn, parse_turns

if TYPE_CHECKING:
    from openai import OpenAI

TARGET_SAMPLE_RATE_HZ = 48_000
TARGET_MP3_BITRATE = "160k"
LOUDNESS_TARGET = "loudnorm=I=-19:TP=-1.5:LRA=7"
GROK_TTS_ENDPOINT = "https://api.x.ai/v1/tts"
PLAYLIST_NAME = "segments.json"
CACHE_NAME_RE = re.compile(r"[a-f0-9]{64}\.mp3")


class TTSAudioError(RuntimeError):
    """Speech synthesis or audio stitching failed."""


def _get_api_key(api_keys: dict[str, str], aliases: tuple[str, ...]) -> str:
    for alias in aliases:
        value = api_keys.get(alias, "").strip()
        if value:
            return value
    raise TTSAudioError(f"Missing API key. Expected one of {', '.join(aliases)}.")


def parse_dialogue_file(dialogue_path: Path, logger: logging.Logger) -> list[DialogueTurn]:
    try:
        turns = parse_turns(dialogue_path.read_text(encoding="utf-8-sig"))
    except (OSError, DialogueFormatError) as exc:
        raise TTSAudioError(f"Could not read dialogue from {dialogue_path}. {exc}") from exc
    logger.info("Parsed %d dialogue turns.", len(turns))
    return turns


def _chunk_text(text: str, limit: int = 850) -> list[str]:
    compact = " ".join(text.split())
    chunks: list[str] = []
    while len(compact) > limit:
        prefix = compact[:limit + 1]
        sentence_end = max(prefix.rfind(punctuation) for punctuation in (". ", "? ", "! ")) + 1
        split_at = sentence_end if sentence_end >= limit // 2 else prefix.rfind(" ")
        if split_at <= 0:
            split_at = limit
        chunks.append(compact[:split_at])
        compact = compact[split_at:].lstrip()
    if compact:
        chunks.append(compact)
    return chunks


def _openai_speech(client: OpenAI, model: str, voice: str, text: str, output: Path) -> None:
    try:
        with client.audio.speech.with_streaming_response.create(
            model=model, voice=voice, input=text, response_format="mp3"
        ) as response:
            response.stream_to_file(output)
    except Exception as exc:
        status = getattr(exc, "status_code", None) or type(exc).__name__
        raise TTSAudioError(f"OpenAI speech request failed ({status}).") from exc


def _grok_speech(api_key: str, voice: str, language: str, text: str, output: Path) -> None:
    retry = Retry(
        total=2, backoff_factor=0.75, allowed_methods={"POST"},
        status_forcelist=(429, 500, 502, 503, 504), raise_on_status=False,
    )
    try:
        with requests.Session() as session:
            session.mount("https://", HTTPAdapter(max_retries=retry))
            response = session.post(
                GROK_TTS_ENDPOINT,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "text": text,
                    "voice_id": voice.lower(),
                    "language": language,
                    "output_format": {
                        "codec": "mp3",
                        "sample_rate": TARGET_SAMPLE_RATE_HZ,
                        "bit_rate": 192000,
                    },
                },
                timeout=(10, 60),
            )
    except requests.RequestException as exc:
        raise TTSAudioError(f"Grok speech request failed ({type(exc).__name__}).") from exc
    if not response.ok:
        raise TTSAudioError(f"Grok speech request returned HTTP {response.status_code} for voice {voice}.")
    output.write_bytes(response.content)


def _is_mp3(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False
    with path.open("rb") as handle:
        header = handle.read(3)
    return header == b"ID3" or (header[0] == 0xFF and header[1] & 0xE0 == 0xE0)


def synthesize_voice_segments(
    *,
    turns: list[DialogueTurn],
    api_keys: dict[str, str],
    tts_provider: str,
    tts_model: str,
    host_a_voice: str,
    host_b_voice: str,
    tts_language: str,
    segments_dir: Path,
    logger: logging.Logger,
    max_workers: int = 4,
) -> list[Path]:
    """Return an ordered list of clips, reusing only identical synthesis requests."""
    provider = tts_provider.strip().lower()
    if provider in {"grok", "xai", "x.ai"}:
        provider = "grok"
        api_key = _get_api_key(api_keys, ("XAI_API_KEY", "XAI", "GROK_API_KEY", "GROK"))
        generate_speech = partial(_grok_speech, api_key=api_key, language=tts_language)
        tts_model = ""
    elif provider == "openai":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise TTSAudioError("Install the OpenAI package from requirements.txt.") from exc
        client = OpenAI(api_key=_get_api_key(api_keys, ("OPENAI_API_KEY", "OPENAI")), timeout=60.0)
        generate_speech = partial(_openai_speech, client=client, model=tts_model)
        tts_language = ""
    else:
        raise TTSAudioError(f"Unsupported TTS provider {tts_provider}.")

    cache = segments_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    ordered_paths: list[Path] = []
    pending: dict[Path, tuple[str, str]] = {}
    for turn in turns:
        voice = host_a_voice if turn.speaker == "Host A" else host_b_voice
        if provider == "grok":
            voice = voice.lower()
        for chunk in _chunk_text(turn.text):
            params = json.dumps([provider, tts_model, voice, tts_language, chunk])
            digest = hashlib.sha256(params.encode("utf-8")).hexdigest()
            path = cache / f"{digest}.mp3"
            ordered_paths.append(path)
            if path not in pending and not _is_mp3(path):
                pending[path] = (voice, chunk)

    if not ordered_paths:
        raise TTSAudioError("The dialogue has no speech to synthesize.")
    logger.info("Rendering %d new voice clips for %d segments.", len(pending), len(ordered_paths))
    if not pending:
        return ordered_paths

    def render(job: tuple[Path, tuple[str, str]]) -> None:
        path, (voice, chunk) = job
        with TemporaryDirectory(prefix=".clip-", dir=cache) as temp_dir:
            temporary = Path(temp_dir) / "voice.mp3"
            generate_speech(voice=voice, text=chunk, output=temporary)
            if not _is_mp3(temporary):
                raise TTSAudioError(f"The {provider} response for voice {voice} did not contain MP3 audio.")
            temporary.replace(path)
        logger.debug("Saved voice clip %s.", path.name)

    with ThreadPoolExecutor(max_workers=min(max(1, max_workers), len(pending))) as pool:
        list(pool.map(render, pending.items()))
    return ordered_paths


def _ffmpeg(args: list[str], *, stdout: int | BinaryIO = subprocess.DEVNULL) -> str:
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-y", *args]
    try:
        result = subprocess.run(command, stdout=stdout, stderr=subprocess.PIPE, check=False)
    except FileNotFoundError as exc:
        raise TTSAudioError("Install ffmpeg and make it available on PATH.") from exc
    log = result.stderr.decode("utf-8", errors="replace")
    if result.returncode:
        raise TTSAudioError(f"ffmpeg failed. {log.strip()[-1200:]}")
    return log


def _master_episode(
    *, paths: list[Path], output_path: Path, logger: logging.Logger, title: str | None = None
) -> Path:
    sample_rate = str(TARGET_SAMPLE_RATE_HZ)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".mp3":
        raise TTSAudioError("Choose an .mp3 output filename.")
    logger.info("Mastering %d speech segments.", len(paths))
    with TemporaryDirectory(prefix=".mix-", dir=output_path.parent) as temp_dir:
        pcm_path = Path(temp_dir) / "speech.pcm"
        with pcm_path.open("wb", buffering=0) as pcm:
            for path in paths:
                _ffmpeg([
                    "-v", "error", "-xerror", "-i", str(path), "-map", "0:a:0",
                    "-ar", sample_rate, "-ac", "1", "-f", "s16le", "pipe:1",
                ], stdout=pcm)

        audio_input = ["-f", "s16le", "-ar", sample_rate, "-ac", "1", "-i", str(pcm_path)]
        analysis = _ffmpeg([*audio_input, "-af", f"{LOUDNESS_TARGET}:print_format=json", "-f", "null", "-"])
        try:
            metrics, _ = json.JSONDecoder().raw_decode(analysis[analysis.rindex("{"):])
            pairs = (("I", "i"), ("LRA", "lra"), ("TP", "tp"), ("thresh", "thresh"))
            measured = [f"measured_{option}={metrics[f'input_{key}']}" for option, key in pairs]
            normalization = ":".join([
                LOUDNESS_TARGET, *measured, f"offset={metrics['target_offset']}", "linear=true",
            ])
            if not math.isfinite(float(metrics["input_i"])):
                normalization = "anull"
                logger.warning("Audio is too short or quiet to measure integrated loudness.")
        except (KeyError, ValueError) as exc:
            raise TTSAudioError("Could not read the ffmpeg loudness measurements.") from exc
        temp_output = Path(temp_dir) / "episode.mp3"
        _ffmpeg([
            "-v", "error", *audio_input, "-af", normalization, "-ar", sample_rate, "-ac", "1",
            "-c:a", "libmp3lame", "-b:a", TARGET_MP3_BITRATE,
            "-metadata", f"title={title or output_path.stem}", "-metadata", "album=DeepPaperCast",
            str(temp_output),
        ])
        temp_output.replace(output_path)

    logger.info("Saved audio to %s", output_path)
    return output_path


def _list_stitch_inputs(segments_dir: Path, output_path: Path) -> list[Path]:
    if not segments_dir.is_dir():
        raise TTSAudioError(f"Segments folder not found: {segments_dir}")
    playlist = segments_dir / PLAYLIST_NAME
    if playlist.is_file():
        try:
            names = json.loads(playlist.read_text(encoding="utf-8"))
            if not isinstance(names, list) or not names or not all(
                isinstance(name, str) and CACHE_NAME_RE.fullmatch(name) for name in names
            ):
                raise ValueError("Expected a list of MP3 cache filenames.")
        except (OSError, ValueError) as exc:
            raise TTSAudioError(f"Cannot read the voice playlist {playlist}.") from exc
        paths = [segments_dir / "cache" / name for name in names]
        missing = next((path for path in paths if not path.is_file()), None)
        if missing:
            raise TTSAudioError(f"Missing cached clip {missing.name}. Render the transcript again.")
        return paths

    def legacy_order(path: Path) -> tuple[int, str]:
        number = path.stem.partition("_")[0]
        return (int(number), path.name.casefold()) if number.isdecimal() else (0, path.name.casefold())

    paths = sorted(
        (
            path for path in segments_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".mp3", ".m4a"}
            and path.name.casefold() != "stitched_podcast.mp3"
            and path.resolve() != output_path.resolve()
        ),
        key=legacy_order,
    )
    if not paths:
        raise TTSAudioError(f"No voice clips found in {segments_dir}.")
    return paths


def stitch_saved_segments(*, segments_dir: Path, output_path: Path, logger: logging.Logger) -> Path:
    """Master a completed playlist or an older folder of MP3/M4A segments."""
    paths = _list_stitch_inputs(segments_dir, output_path)
    if output_path.resolve() in {path.resolve() for path in paths}:
        raise TTSAudioError("Choose an output path outside the input clips.")
    return _master_episode(paths=paths, output_path=output_path, logger=logger)


def synthesize_audio_from_dialogue(
    *,
    dialogue_path: Path,
    api_keys: dict[str, str],
    tts_provider: str,
    tts_model: str,
    host_a_voice: str,
    host_b_voice: str,
    tts_language: str,
    output_dir: Path,
    logger: logging.Logger,
    output_name: str | None = None,
    max_workers: int = 4,
) -> Path:
    """Render a transcript and publish its MP3 and ordered playlist."""
    if not shutil.which("ffmpeg"):
        raise TTSAudioError("Install ffmpeg and make it available on PATH.")
    segments_dir = output_dir / "voice_segments"
    paths = synthesize_voice_segments(
        turns=parse_dialogue_file(dialogue_path, logger),
        api_keys=api_keys,
        tts_provider=tts_provider,
        tts_model=tts_model,
        host_a_voice=host_a_voice,
        host_b_voice=host_b_voice,
        tts_language=tts_language,
        segments_dir=segments_dir,
        logger=logger,
        max_workers=max_workers,
    )
    title = output_name or dialogue_path.stem
    with TemporaryDirectory(prefix=".playlist-", dir=segments_dir) as temp_dir:
        staged_playlist = Path(temp_dir) / PLAYLIST_NAME
        staged_playlist.write_text(json.dumps([path.name for path in paths], indent=2) + "\n", encoding="utf-8")
        audio = _master_episode(paths=paths, output_path=output_dir / f"{title}.mp3", logger=logger, title=title)
        staged_playlist.replace(segments_dir / PLAYLIST_NAME)
    return audio
