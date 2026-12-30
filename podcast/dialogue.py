"""The shared plain-text format for written and recorded dialogue."""

import re
from dataclasses import dataclass


SPEAKER_RE = re.compile(r"^(Host\s*A|Host\s*B|Person\s*A|Person\s*B)\s*:\s*(.*)$", re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"^```(?:text|plaintext|txt)?$", re.IGNORECASE)


class DialogueFormatError(ValueError):
    """The transcript cannot be interpreted as dialogue."""


@dataclass
class DialogueTurn:
    speaker: str
    text: str

    def as_line(self) -> str:
        return f"{self.speaker}: {self.text}"


def canonical_speaker(label: str) -> str:
    return f"Host {label[-1].upper()}"


def parse_turns(raw: str, *, strict: bool = False) -> list[DialogueTurn]:
    """Read canonical labels and legacy Person A/B labels, with wrapped lines allowed for files."""
    turns: list[DialogueTurn] = []
    for line_no, raw_line in enumerate(raw.lstrip("\ufeff").splitlines(), start=1):
        line = raw_line.strip()
        if not line or CODE_FENCE_RE.fullmatch(line):
            continue
        match = SPEAKER_RE.fullmatch(line)
        if match and match[2]:
            turns.append(DialogueTurn(canonical_speaker(match[1]), match[2]))
        elif strict:
            raise DialogueFormatError(f"Line {line_no} must have a speaker label and spoken text.")
        elif not match and turns:
            turns[-1].text += f" {line}"
    if not turns:
        raise DialogueFormatError("Expected dialogue lines beginning with Host A: or Host B:.")
    return turns
