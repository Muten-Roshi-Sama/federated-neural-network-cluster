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




























# ----- end ------