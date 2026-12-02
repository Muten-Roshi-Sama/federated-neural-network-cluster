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
    """One raw log file → one row per line, with its attack labels attached (None = benign).
    An empty file gives an empty table (e.g. apache2 in fox).
    """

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


# --------------- 5. Timestamps --------------

# Compiled ONCE, when the module is imported.
_RE_JSON_TS       = re.compile(r'"@timestamp"\s*:\s*"([^"]+)"')
_RE_APACHE_ACCESS = re.compile(r"\[(\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2} [+-]\d{4})\]")
_RE_APACHE_ERROR  = re.compile(r"\[([A-Za-z]{3} [A-Za-z]{3}\s+\d{1,2} \d{2}:\d{2}:\d{2}(?:\.\d+)? \d{4})\]")
_RE_AUDIT_EPOCH   = re.compile(r"audit\((\d+\.\d+):")
_RE_VPN_START     = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\b")
_RE_SYSLOG        = re.compile(r"^([A-Za-z]{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s")


def extract_timestamp(line: str, year: int) -> datetime | None:
    """Find the time in one raw log line, whatever its format. Returns UTC, or None if no format matches.

    Formats without a timezone (apache error, VPN, syslog) are assumed to be UTC:
    in fox, labeled dnsmasq lines match attacks.log (which is UTC) to the second.
    """
    if not line: return None

    # 1. JSON (monitoring):  "@timestamp":"2022-01-18T12:39:39.321Z"
    if line.startswith("{"):
        m = _RE_JSON_TS.search(line)
        if m:
            try:
                return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                pass

    # 2. Apache access:  [18/Jan/2022:12:38:00 +0000]
    m = _RE_APACHE_ACCESS.search(line)
    if m:
        try:
            return datetime.strptime(m.group(1), "%d/%b/%Y:%H:%M:%S %z").astimezone(timezone.utc)
        except ValueError:
            pass

    # 3. Apache error:  [Tue Jan 18 12:38:00.123456 2022]   (with or without microseconds)
    m = _RE_APACHE_ERROR.search(line)
    if m:
        for fmt in ("%a %b %d %H:%M:%S.%f %Y", "%a %b %d %H:%M:%S %Y"):
            try:
                return datetime.strptime(m.group(1), fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue

    # 4. Linux audit:  audit(1642205342.071:371)   → seconds since 1970-01-01
    m = _RE_AUDIT_EPOCH.search(line)
    if m:
        return datetime.fromtimestamp(float(m.group(1)), tz=timezone.utc)

    # 5. OpenVPN:  "2022-01-18 11:59:00 ..." at the start of the line
    m = _RE_VPN_START.match(line)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    # 6. Syslog (auth, dnsmasq):  "Jan 15 00:00:03" at the start — no year in the line, so we add it
    m = _RE_SYSLOG.match(line)
    if m:
        try:
            return datetime.strptime(f"{year} {m.group(1)}", "%Y %b %d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    return None


def add_timestamps(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Add a `datetime` column (UTC) to a table from read_log_file. No recognisable time → NaT."""
    df["datetime"] = pd.to_datetime([extract_timestamp(c, year) for c in df["content"]], utc=True)
    return df


def simulation_window(silo: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(start, end) of the simulation from <silo>/dataset.yaml, in UTC. Lines outside it are setup noise."""
    with open(silo_path(silo) / "dataset.yaml") as f:
        meta = yaml.safe_load(f)
    return pd.Timestamp(meta["start"], tz="UTC"), pd.Timestamp(meta["end"], tz="UTC")




# ----------- 6. Monitoring JSON (CPU)----------

# Password cracking leaves no logs, BUT keeps CPU at 100% usage for 35minutes ! 
# ---> CPU usage can be an indicator of an attack.

# Flattened JSON key to  numeric column in our table.
#   - simply rename into easier names
#   - dropped idle.pct, which is simply cores-total, so no new information from it.
CPU_FIELDS = {
    "system.cpu.total.pct":  "cpu_total",    # all non-idle time
    "system.cpu.user.pct":   "cpu_user",     # normal programs (e.g. a password cracker)
    "system.cpu.system.pct": "cpu_system",   # the kernel
    "system.cpu.iowait.pct": "cpu_iowait",   # waiting for disk
    "system.cpu.cores":      "cpu_cores",    # number of cores, to normalise the others
}

#TODO: add better explanations.
def flatten_json(d, parent: str = "", out: dict | None = None) -> dict:
    """Nested dict to flat dict with dotted keys: {"a": {"b": 1}} → {"a.b": 1}. (Upstream `_flatten`, unchanged.)"""
    if out is None:
        out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            flatten_json(v, f"{parent}.{k}" if parent else k, out)
    elif isinstance(d, list):
        out[parent] = ",".join(str(x) for x in d)
    else:
        out[parent] = d
    return out


def render_json_line(flat: dict) -> str:
    """Flat dict to one readable log-like line: '<time> <host> <module>/<dataset> key=value ...'.
    """
    head = f"{flat.get('@timestamp', '')} {flat.get('host.name', '')} " \
           f"{flat.get('event.module', '')}/{flat.get('event.dataset', '')}"
    skip = {"@timestamp", "host.name", "event.module", "event.dataset"}
    keys = [k for k in CPU_FIELDS if k in flat] + sorted(k for k in flat if k not in skip and k not in CPU_FIELDS)
    return head + " " + " ".join(f"{k}={flat[k]}" for k in keys)


def expand_json_lines(df: pd.DataFrame) -> pd.DataFrame:
    """For JSON lines: rewrite `content` as readable text, and copy the CPU numbers into columns.
    Non-JSON rows get NaN in the CPU columns."""

    if df.empty: return df   # if empty log file, nothing to expand

    is_json = df["content"].str.startswith("{")
    if not is_json.any(): return df

    texts, cpu_rows = [], []
    for raw in df.loc[is_json, "content"]:
        try:
            flat = flatten_json(json.loads(raw))
        except json.JSONDecodeError:          # broken JSON: keep the raw text, no numbers
            texts.append(raw)
            cpu_rows.append({})
            continue
        texts.append(render_json_line(flat))
        cpu_rows.append({col: flat.get(key) for key, col in CPU_FIELDS.items()})

    df.loc[is_json, "content"] = texts
    cpu = pd.DataFrame(cpu_rows, index=df.index[is_json], columns=list(CPU_FIELDS.values()))
    return df.join(cpu)



# --------------- 7. One timeline: merge, filter, sort, clean, label --------------

def build_timeline(tables: list[pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Per-file tables → one time-sorted table for the whole silo.
    Drops lines without a timestamp or outside [start, end), then adds `clean_content` and `attack` (0/1)."""
    
    df = pd.concat([t for t in tables if len(t)], ignore_index=True) # stack tables, matching columns

    # --- what to drop ---
    no_time = df["datetime"].isna()      # masks, shouldnt be incuded ?
    outside = ~no_time & ((df["datetime"] < start) | (df["datetime"] >= end))
    drop = no_time | outside
    lost_attacks = df.loc[drop, "labels"].notna().sum() # counts attack lines amongst dropped rows (should be 0 !)

    print(f"lines total        : {len(df):,}")
    print(f"  no timestamp     : {no_time.sum():,}")
    print(f"  outside window   : {outside.sum():,}   ({start} → {end})")
    print(f"  attack lines lost: {lost_attacks:,}")
    df = df[~drop]

    # --- one timeline ---
    #   - merge all log sources by time (DNS, audit and VPN lines from 12:38 end up next to each other)
    #   - stable sort to keep the line order (line 2079 before 2080)
    df = df.sort_values("datetime", kind="stable").reset_index(drop=True)

    # --- derived columns ---
    df["clean_content"] = df["content"].map(clean_line)
    df["attack"] = df["labels"].notna().astype("int8")
    print(f"kept               : {len(df):,}   attack lines: {df['attack'].sum():,} ({df['attack'].mean():.2%})")
    return df




# ------------------- 8. One silo, end to end ------------------------------------------------------

class AITSilo:
    """One AIT testbed (e.g. "fox"): run the pipeline once, save it as parquet, load it back in seconds.

    Usage:
        fox = AITSilo("fox")
        fox.files()          # what will be read — check first
        fox.run()            # raw logs -> one labeled timeline   (minutes)
        fox.save()           # datasets/processed/ait/fox.parquet
        fox.load()           # later sessions: read the parquet   (seconds)
    """

    def __init__(self, name: str, sources: list[LogSource] = SOURCES):
        self.name = name
        self.sources = sources
        self.df: pd.DataFrame | None = None        # filled by run() or load()

    @property
    def out_path(self) -> Path:
        return OUT_ROOT / f"{self.name}.parquet"

    def files(self) -> pd.DataFrame:
        """Which files run() would read (Part 3). Look at this before running."""
        return describe_files(find_log_files(self.name, self.sources))

    def run(self) -> pd.DataFrame:
        """Raw logs → one labeled, time-sorted table (Parts 3–7)."""
        start, end = simulation_window(self.name)
        tables = []
        for f in find_log_files(self.name, self.sources):
            t = read_log_file(f)                  # Part 4: lines + labels
            t = add_timestamps(t, start.year)     # Part 5: UTC datetime
            t = expand_json_lines(t)              # Part 6: CPU numbers
            tables.append(t)
        self.df = build_timeline(tables, start, end)   # Part 7
        return self.df

    def save(self) -> Path:
        if self.df is None:
            raise RuntimeError("Nothing to save. Call run() first.")
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        self.df.to_parquet(self.out_path, index=False)
        print(f"saved → {self.out_path}  ({self.out_path.stat().st_size / 1e6:.1f} MB)")
        return self.out_path

    def load(self) -> pd.DataFrame:
        if not self.out_path.exists():
            raise FileNotFoundError(f"{self.out_path} not found. Run AITSilo('{self.name}').run() and .save() first.")
        self.df = pd.read_parquet(self.out_path)
        return self.df

    def summary(self) -> pd.DataFrame:
        """Lines and attack lines per source — the sanity-check table."""
        if self.df is None:
            raise RuntimeError("No data. Call run() or load() first.")
        return self.df.groupby("source")["attack"].agg(lines="size", attacks="sum")













# ----- end ------