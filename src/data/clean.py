"""Log line cleaning — replace variable parts with placeholders.

Consumed by ait/src/prepare.py. Edit _PATTERNS to tune what gets normalized.
"""

import re

_PATTERNS = [
    # 1. Long hex strings (hashes, session IDs)
    (re.compile(r"\b[0-9a-fA-F]{20,}\b"), "<HEX_DATA>"),
    # 2. Memory addresses (bare 0x... or key=0x..., or key=long-hex)
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<MEMORY_ADDR>"),
    (re.compile(r"\b[a-zA-Z0-9_]+=0x[0-9a-fA-F]+\b"), "<MEMORY_ADDR>"),
    (re.compile(r"\b[a-zA-Z0-9_]+=[0-9a-fA-F]{8,16}\b"), "<MEMORY_ADDR>"),
    # 3. File descriptors
    (re.compile(r"\b(?:fd|handle|descriptor)=\d+\b"), "<FILE_DESC>"),
    # 4. Process/user/session IDs (audit + syslog style)
    (re.compile(r"\b(?:pid|ppid|tid|uid|gid|sid|auid|ses)=\d+\b"), "<ID>"),
    # 5. Timestamps embedded inside content
    (
        re.compile(
            r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
        ),
        "<TIMESTAMP>",
    ),
    # 6. Long numeric sequences (unix timestamps, hashes)
    (re.compile(r"\b\d{10,}\b"), "<LONG_NUM>"),
    # 7. IPv4 addresses
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<IP>"),
    # 8. Long file paths (4+ segments)
    (re.compile(r"(?:/[a-zA-Z0-9_.-]+){4,}"), "<FILE_PATH>"),
    # 9. URLs
    (re.compile(r"https?://\S+"), "<URL>"),
    # 10. Email addresses
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "<EMAIL>"),
]

_WS = re.compile(r"\s+")
_EMPTY_BRACKETS = re.compile(r"\[\s*\]|\(\s*\)|<\s*>")


def clean_line(text: str) -> str:
    """Normalize a raw log line: replace variable parts, collapse whitespace."""
    if not text:
        return text
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    text = _WS.sub(" ", text)
    text = _EMPTY_BRACKETS.sub("", text)
    return text.strip()