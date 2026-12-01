"""Prepare one AIT testbed: raw logs + labels → single cleaned DataFrame.

Output columns:
    line          int        1-indexed line number within the original log file
    content       str        raw content (JSON-flattened for metricbeat logs)
    clean_content str        cleaned version (see ait/src/clean.py)
    labels        list|None  attack labels assigned to this line (None = benign)
    Label         int        0 (benign) or 1 (attack)
    source        str        e.g. "intranet_server/audit"
    host          str        e.g. "intranet_server"
    log_type      str        e.g. "audit"
    datetime      datetime64 UTC timestamp extracted from the line

Usage:
    python -m ait.src.prepare --dataset fox
    python -m ait.src.prepare --dataset fox --include "audit,dnsmasq"
    python -m ait.src.prepare --dataset fox --include-all
"""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from ait.src.clean import clean_line


# ─── Log types to load by default ────────────────────────────────────────────
# Skips by default:
#   suricata  (2 GB, 0 labels)
#   apache2   (access/error logs — no labels in this silo's scenario)
#   horde     (0 labels)
#   internal_share/logs/audit (2 labels — marginal)
#   attacker_0 (the attacker's own logs — MUST never train on these)
DEFAULT_INCLUDE = ["audit", "auth", "dnsmasq", "openvpn", "logstash"]


# ─── Timestamp extraction ─────────────────────────────────────────────────────
_RE_JSON_TS       = re.compile(r'"@timestamp"\s*:\s*"([^"]+)"')
_RE_APACHE_ACCESS = re.compile(r'\[(\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2} [+-]\d{4})\]')
_RE_APACHE_ERROR  = re.compile(r'\[([A-Za-z]{3} [A-Za-z]{3}\s+\d{1,2} \d{2}:\d{2}:\d{2}(?:\.\d+)? \d{4})\]')
_RE_AUDIT_EPOCH   = re.compile(r"audit\((\d+\.\d+):")
_RE_VPN_START     = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\b")
_RE_ISO_START     = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\b")
_RE_SYSLOG        = re.compile(r"^([A-Za-z]{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s")


def extract_timestamp(line: str, default_year: int = 2022) -> Optional[datetime]:
    """Extract a timezone-aware UTC datetime from one raw log line."""
    if not line:
        return None

    # 1. JSON @timestamp
    if line.startswith("{") and '"@timestamp"' in line:
        m = _RE_JSON_TS.search(line)
        if m:
            try:
                return datetime.fromisoformat(
                    m.group(1).replace("Z", "+00:00")
                ).astimezone(timezone.utc)
            except ValueError:
                pass

    # 2. Apache access
    m = _RE_APACHE_ACCESS.search(line)
    if m:
        try:
            return datetime.strptime(m.group(1), "%d/%b/%Y:%H:%M:%S %z").astimezone(timezone.utc)
        except ValueError:
            pass

    # 3. Apache error
    m = _RE_APACHE_ERROR.search(line)
    if m:
        for fmt in ("%a %b %d %H:%M:%S.%f %Y", "%a %b %d %H:%M:%S %Y"):
            try:
                return datetime.strptime(m.group(1), fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue

    # 4. Linux audit epoch
    m = _RE_AUDIT_EPOCH.search(line)
    if m:
        try:
            return datetime.fromtimestamp(float(m.group(1)), tz=timezone.utc)
        except ValueError:
            pass

    # 5. VPN line-start "YYYY-MM-DD HH:MM:SS"
    m = _RE_VPN_START.match(line)
    if m:
        try:
            return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    # 6. ISO timestamp at line-start (metricbeat flattened output)
    m = _RE_ISO_START.match(line)
    if m:
        try:
            return datetime.fromisoformat(m.group(1).replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            pass

    # 7. Syslog (no year → assume default_year)
    m = _RE_SYSLOG.match(line)
    if m:
        try:
            return datetime.strptime(
                f"{default_year} {m.group(1)}", "%Y %b %d %H:%M:%S"
            ).replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    return None


# ─── JSON flattening (metricbeat / logstash logs) ────────────────────────────
def _flatten_dict(d, parent="", out=None):
    if out is None:
        out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{parent}.{k}" if parent else k
            _flatten_dict(v, key, out)
    elif isinstance(d, list):
        out[parent] = ",".join(str(x) for x in d)
    else:
        out[parent] = d
    return out


def flatten_json_log(raw: str) -> str:
    """Flatten a JSON log entry into log-like text: '<ts> <host> <module>/<dataset> k=v ...'."""
    obj = json.loads(raw)
    flat = _flatten_dict(obj)
    ts      = flat.get("@timestamp", "")
    host    = flat.get("host.name", "")
    module  = flat.get("event.module", "")
    dataset = flat.get("event.dataset", "")
    head    = f"{ts} {host} {module}/{dataset}".strip()

    used = {"@timestamp", "host.name", "event.module", "event.dataset"}
    parts = [f"{k}={flat[k]}" for k in sorted(flat) if k not in used]
    return (head + " " + " ".join(parts)).strip()


# ─── Labels ──────────────────────────────────────────────────────────────────
def load_labels(label_path: Path) -> dict[int, list[str]]:
    """Load a JSONL label file → {line_number: [labels]}. Line numbers are 1-indexed."""
    if not label_path.exists():
        return {}
    result = {}
    with open(label_path) as f:
        for raw in f:
            if not raw.strip():
                continue
            rec = json.loads(raw)
            result[rec["line"]] = rec["labels"]
    return result


# ─── One log file ────────────────────────────────────────────────────────────
def load_one_log(log_path: Path, label_path: Optional[Path], source: str) -> pd.DataFrame:
    """Load one log file; attach labels by 1-indexed line number (FIXES the notebook bug)."""
    labels_by_line = load_labels(label_path) if label_path else {}
    rows = []
    with open(log_path, errors="replace") as f:
        for i, line in enumerate(f, start=1):  # ← 1-indexed, matches label spec
            line = line.rstrip("\n")

            # Extract timestamp from raw line (handles JSON via @timestamp)
            dt = extract_timestamp(line)

            # Flatten JSON (metricbeat) so the content is log-like for parsing
            content = line
            if line.startswith("{"):
                try:
                    content = flatten_json_log(line)
                except Exception:
                    content = line  # keep raw if parse fails

            rows.append({
                "line": i,
                "content": content,
                "labels": labels_by_line.get(i),
                "source": source,
                "datetime": dt,
            })
    return pd.DataFrame(rows)


# ─── Whole testbed ───────────────────────────────────────────────────────────
def _classify_source(log_path: Path, gather_dir: Path) -> str:
    """Return a readable source label like 'intranet_server/audit'."""
    rel = log_path.relative_to(gather_dir)
    host = rel.parts[0]
    log_type = rel.parts[-2] if len(rel.parts) > 2 else "logs"
    return f"{host}/{log_type}"


def _matches(log_path: Path, gather_dir: Path, include: list[str]) -> bool:
    rel = str(log_path.relative_to(gather_dir)).lower()
    return any(inc.lower() in rel for inc in include)


def _get_default_year(testbed_path: Path) -> int:
    """Read simulation year from dataset.yaml (fallback 2022)."""
    yaml_path = testbed_path / "dataset.yaml"
    if yaml_path.exists():
        try:
            with open(yaml_path) as f:
                meta = yaml.safe_load(f)
            start = str(meta.get("start", ""))
            if start[:4].isdigit():
                return int(start[:4])
        except Exception:
            pass
    return 2022


def load_testbed(
    testbed_path: Path,
    include: Optional[list[str]] = None,
    drop_no_timestamp: bool = True,
) -> pd.DataFrame:
    """Load one testbed's logs and labels into a single DataFrame."""
    gather_dir = testbed_path / "gather"
    labels_dir = testbed_path / "labels"

    if not gather_dir.exists():
        raise FileNotFoundError(f"gather/ not found in {testbed_path}")

    if include is None:
        include = DEFAULT_INCLUDE

    default_year = _get_default_year(testbed_path)
    print(f"Using default_year={default_year} (for syslog lines without a year)\n")

    all_frames = []
    skipped = []

    for log_path in sorted(gather_dir.rglob("*.log")):
        if not _matches(log_path, gather_dir, include):
            skipped.append(log_path)
            continue

        rel = log_path.relative_to(gather_dir)
        label_path = labels_dir / rel
        source = _classify_source(log_path, gather_dir)

        frame = load_one_log(
            log_path,
            label_path if label_path.exists() else None,
            source,
        )

        if drop_no_timestamp:
            n_before = len(frame)
            frame = frame.dropna(subset=["datetime"]).reset_index(drop=True)
            n_dropped = n_before - len(frame)
        else:
            n_dropped = 0

        labeled = frame["labels"].notna().sum()
        print(
            f"  {source:40s} {len(frame):>8,} rows  "
            f"({labeled:>6,} labeled)  "
            f"[{n_dropped:,} no-timestamp dropped]"
        )
        all_frames.append(frame)

    if not all_frames:
        raise RuntimeError("No logs loaded — check your --include filter")

    df = (
        pd.concat(all_frames, ignore_index=True)
        .sort_values("datetime")
        .reset_index(drop=True)
    )

    # Derived columns
    df["host"]          = df["source"].str.split("/").str[0]
    df["log_type"]      = df["source"].str.split("/").str[-1]
    df["Label"]         = df["labels"].notna().astype(int)
    df["clean_content"] = df["content"].apply(clean_line)

    if skipped:
        print(f"\n  skipped {len(skipped)} log files (not in include list)")

    return df


# ─── CLI ─────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Prepare one AIT testbed.")
    p.add_argument("--dataset", required=True, help="Testbed name (e.g. fox)")
    p.add_argument("--root", type=Path, default=Path("datasets/ait"),
                   help="Parent directory containing extracted testbeds")
    p.add_argument("--out", type=Path, default=Path("datasets/processed/ait"),
                   help="Output directory")
    p.add_argument("--include", default=None,
                   help="Comma-separated log-type substrings (default: audit,auth,dnsmasq,openvpn,logstash)")
    p.add_argument("--include-all", action="store_true",
                   help="Load every log file, including suricata and apache")
    p.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    p.add_argument("--keep-no-ts", action="store_true",
                   help="Keep lines without a parseable timestamp")
    args = p.parse_args()

    if args.include_all:
        include = None
    elif args.include:
        include = [s.strip() for s in args.include.split(",")]
    else:
        include = DEFAULT_INCLUDE

    testbed_path = args.root / args.dataset
    print(f"Loading {args.dataset} from {testbed_path}")
    print(f"Include filter: {include or 'ALL'}\n")

    df = load_testbed(
        testbed_path,
        include=include,
        drop_no_timestamp=not args.keep_no_ts,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / f"{args.dataset}_prepared.{args.format}"
    if args.format == "parquet":
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)

    # ── Summary ──
    print(f"\nWrote {out_path}")
    print(f"Total rows: {len(df):,}")
    print(f"Labeled:    {df['Label'].sum():,} ({df['Label'].mean():.2%})")
    print("\nPer log type:")
    summary = (
        df.groupby("log_type")["Label"]
        .agg(["size", "sum"])
        .assign(pct=lambda d: (d["sum"] / d["size"] * 100).round(2))
        .rename(columns={"size": "rows", "sum": "labeled", "pct": "pct_labeled"})
    )
    print(summary.to_string())

    # ── Sanity: sample a few labeled lines ──
    print("\nSample labeled lines (verify these really look like attacks):")
    n_sample = min(5, int(df["Label"].sum()))
    if n_sample:
        for _, row in df[df["Label"] == 1].sample(n_sample, random_state=42).iterrows():
            print(f"  [{row['source']}:{row['line']}]  {row['labels']}")
            print(f"    {row['content'][:140]}")


if __name__ == "__main__":
    main()