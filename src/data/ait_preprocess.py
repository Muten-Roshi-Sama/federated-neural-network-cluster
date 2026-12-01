"""AIT-LDS v2.1 preprocessing: raw logs + labels → one labeled, time-sorted table per silo.

Adapted from the AITv2.0 pipeline by AnomalyDetectionForAPTs:
https://github.com/AnomalyDetectionForAPTs/AITv2.0-Multi-Attack-Dataset-Processing-Pipeline

Changes vs. original:
    - original used the v2.0 dataset, I use the newer v2.1.
    - label line numbers are 1-indexed (original attached each label to the next line)
    - every label file is used, not only the first one per source
    - sources without label files no longer crash
    - lines outside the simulation window (dataset.yaml) are dropped
    - CPU usage kept as a numeric column
    - parquet instead of CSV (keeps the `labels` lists intact)
"""

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from src.utils import PROJECT_ROOT, STORE_ROOT
from src.data.clean import clean_line

AIT_ROOT = PROJECT_ROOT / "datasets" / "ait"     # raw silos: datasets/ait/fox/...
OUT_ROOT = STORE_ROOT / "ait"                   # our output tables


# ------- 2. List of Sources -----------------------------------------------------

@dataclass(frozen=True)
class LogSource:
    """One kind of log we read from every silo."""
    name:    str      # short id, becomes the `source` column
    host:    str     # machine whose behaviour this log describes
    pattern: str    # glob pattern, relative to <silo>/gather/


# Allow-list: ONLY these files are read. Everything else (attacker_0, suricata, …) is ignored by construction.
SOURCES = [
    LogSource("apache_access",    "intranet_server", "intranet_server/logs/apache2/*access.log*"),
    LogSource("apache_error",     "intranet_server", "intranet_server/logs/apache2/*error.log*"),
    LogSource("intranet_auth",    "intranet_server", "intranet_server/logs/*auth.log*"),
    LogSource("intranet_audit",   "intranet_server", "intranet_server/logs/audit/*audit.log*"),
    LogSource("intranet_cpu",     "intranet_server", "monitoring/logs/logstash/intranet-server/*system.cpu.log*"),
    LogSource("fileshare_audit",  "internal_share",  "internal_share/logs/audit/*audit.log*"),
    LogSource("firewall_dns",     "inet-firewall",   "inet-firewall/logs/*dnsmasq.log*"),
    LogSource("vpn",              "vpn",             "vpn/logs/*openvpn.log*"),
]


# --------------- 3. Matching Logs with Labels --------------

@dataclass(frozen=True)
class LogFile:
    """One raw log file, matched to its label file (if it has one)."""
    source:     LogSource      # which entry of SOURCES it came from.
    log_path:   Path           # raw path.
    label_path: Path | None    # Label path, if it exists. None = file contains no attack lines


def silo_path(silo: str) -> Path:
    """Folder of one extracted silo, e.g. datasets/ait/fox. Fails loudly if it's missing."""
    path = AIT_ROOT / silo
    if not (path / "gather").is_dir():
        raise FileNotFoundError(
            f"{path / 'gather'} not found. Download first: "
            f"python src/data/download_ait_no_pcaps.py --silos {silo}"
        )
    return path


def find_log_files(silo: str, sources: list[LogSource] = SOURCES) -> list[LogFile]:
    """Every log file matching `sources`, each paired with its label file."""
    root = silo_path(silo)
    gather, labels = root / "gather", root / "labels"

    found = []
    for source in sources:
        for log_path in sorted(gather.glob(source.pattern)):
            if not log_path.is_file():
                continue
            label_path = labels / log_path.relative_to(gather)    # labels/ mirrors gather/
            found.append(LogFile(source, log_path, label_path if label_path.exists() else None))
    return found


def describe_files(files: list[LogFile]) -> pd.DataFrame:
    """What we're about to read, one row per file. Look at this BEFORE reading anything."""
    return pd.DataFrame([
        {
            "source":  f.source.name,
            "file":    str(f.log_path.relative_to(AIT_ROOT)),
            "mb":      round(f.log_path.stat().st_size / 1e6, 2),
            "labeled": f.label_path is not None,
        }
        for f in files
    ])


# ------------ 4. Reading labels and log files --------------

def load_labels(label_path: Path | None) -> dict[int, list[str]]:
    """Label file to {line_number: [attack labels]}. Line numbers are 1-indexed, as in AIT.
        - dropped 'rules', its for debugging only when creating the dataset. Not for training.
    """
    if label_path is None:              # no label file so every line is benign
        return {}

    labels = {}
    with open(label_path) as f:
        for raw in f:
            if raw.strip():                                  # skip blank lines
                record = json.loads(raw)                     # {"line": 2079, "labels": [...], "rules": {...}}
                labels[record["line"]] = record["labels"]    # keep only what we need
    return labels


def read_log_file(log_file: LogFile) -> pd.DataFrame:
    """One raw log file → one row per line, with its attack labels attached (None = benign)."""
    labels = load_labels(log_file.label_path)

    with open(log_file.log_path, errors="replace") as f:
        lines = [line.rstrip("\n") for line in f]

    # Sanity check: every label must point to a line that exists.
    orphans = [n for n in labels if not 1 <= n <= len(lines)]
    if orphans:
        raise ValueError(f"{log_file.log_path}: {len(orphans)} labels point outside the file, e.g. line {orphans[0]}")

    line_numbers = range(1, len(lines) + 1)     #! <<<<<--------- 1-indexed, like the labels. (Upstream: range(len(lines)) → off by one)
    return pd.DataFrame({
        "source":  log_file.source.name,
        "host":    log_file.source.host,
        "file":    log_file.log_path.name,
        "line":    line_numbers,
        "content": lines,
        "labels":  [labels.get(n) for n in line_numbers],
    })

























# ----- end ------