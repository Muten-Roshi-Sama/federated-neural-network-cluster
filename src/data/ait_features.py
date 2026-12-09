"""AIT-LDS v2.1 features (stage 2): one silo's timeline (stage-1 parquet) → model inputs.

Silo-agnostic: the only silo-specific setting is the time split, in SPLITS.


shaw.parquet (stage 1)
    │
    ├─ 1. Setup + time split (train / val / test)
    ├─ 2. Templates: line → event type, per source
    ├─ 3. Vocabulary: template → ID, fit on TRAIN only (rare/unseen → "<OTHER>" per source)
    │
    ├─ 4. Windows → count vectors + CPU features + labels ──▶ AE, VAE
    ├─ 5. Sequences of template IDs + labels             ──▶ LSTM
    │
    └─ 6. Class `AITFeatures`: build / save / load (like AITSilo)


"""


import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, asdict


from src.utils import STORE_ROOT
from src.data.ait_preprocess import AITSilo, SOURCES

FEATURES_ROOT = STORE_ROOT / "ait" / "features"      # datasets/processed/ait/features/<silo>/...


# ------- 1. Time split -------------------------------------------------------

@dataclass(frozen=True)
class Split:
    """Time-based split of one silo. Each period is [start, end) in UTC.
    Never random: neighbouring minutes are nearly identical, so a random split leaks the test set into training."""
    train: tuple[str, str]
    val:   tuple[str, str]
    test:  tuple[str, str]


SPLITS = {
    # shaw: 6 days; attack 01-29 14:37–15:21; only 2 dnsteal lines (01-28 21:08) → cleanest normal period of all silos
    "shaw": Split(train=("2022-01-25", "2022-01-28"),    # 3 normal days
                  val  =("2022-01-28", "2022-01-29"),    # 1 normal day   → threshold, tuning
                  test =("2022-01-29", "2022-01-31")),   # attack day + 1 normal day after → detection + false alarms
    # other silos: add one entry here (use the attack-step timeline in 03-ait-preprocessing to pick the dates)
}


def assign_split(times: pd.Series, split: Split) -> pd.Series:
    """Label each timestamp 'train' / 'val' / 'test' (or 'none' if outside all three)."""
    out = pd.Series("none", index=times.index)
    for name in ("train", "val", "test"):
        start, end = (pd.Timestamp(t, tz="UTC") for t in getattr(split, name))
        out[(times >= start) & (times < end)] = name
    return out




# ------- 2. Templates: line to event type -------------------------------------
# Rule: drop what varies randomly (times, ids, ports, sizes, user names),
#       keep what describes WHAT happened (program, action, outcome, root vs. other user).

_SYSLOG_HEAD = re.compile(r"^[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+")     # "Jan 27 12:44:56 "
_PID         = re.compile(r"\[\d+\]")                                           # "dnsmasq[14596]" → "dnsmasq"
_IP          = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")              # IPv4 with optional :port
_DOMAIN = re.compile(r"\b(?:[A-Za-z0-9_-]+\.)+[A-Za-z]{2,}\b")
_ROOT_UID    = re.compile(r"\b(uid|euid|auid)=0\b")                             # uid=0 means root → keep it visible
_USER = re.compile(r"(?:(?<=\buser )|(?<=sudo: )|(?<=\bfor ))(?!root\b|user\b|pam_unix\b)[a-z_][\w-]*")
_PWD         = re.compile(r"PWD=\S+")                                           # working dir contains user names
_COMMAND     = re.compile(r"COMMAND=(\S+).*$")                                  # keep the program, drop its arguments
_NUM         = re.compile(r"\b\d+\b")
_SPACES      = re.compile(r"\s+")
_IP6         = re.compile(r"(?<![\w:])(?=[0-9a-fA-F:]*:[0-9a-fA-F:]*:)[0-9a-fA-F:]{2,}(?![\w:])")   # 2a00:1450:400d:80c::200e
_SSH_KEY     = re.compile(r"SHA256:\S+")      # ssh key fingerprint, different for every key


# see template list after function definitions


def _mask(text: str) -> str:
    """Generic last step for every source: IPs → <IP>, remaining numbers → <NUM>, tidy spaces."""
    text = _IP.sub("<IP>", text)
    text = _NUM.sub("<NUM>", text)
    return _SPACES.sub(" ", text).strip()


def _tpl_dns(line: str) -> str:
    """dnsmasq: 'Jan 27 12:44:56 dnsmasq[14596]: query[A] x.y.com from 10.0.0.5' → 'dnsmasq: query[A] <DOMAIN> from <IP>'."""
    s = _SYSLOG_HEAD.sub("", line)
    s = _PID.sub("", s)
    s = _IP6.sub("<IP>", s)
    s = _DOMAIN.sub("<DOMAIN>", s)
    return _mask(s)


def _tpl_syslog(line: str) -> str:
    """auth.log and other syslog lines. Keeps the program and message; root stays visible, other users → <USER>."""
    s = _SYSLOG_HEAD.sub("", line)
    s = _PID.sub("", s)
    s = _ROOT_UID.sub(r"\1=root", s)
    s = _USER.sub("<USER>", s)
    s = _USER.sub("<USER>", s)
    s = _SSH_KEY.sub("SHA256:<KEY>", s) 
    s = _PWD.sub("PWD=<PATH>", s)
    s = _COMMAND.sub(r"COMMAND=\1", s)
    return _mask(s)




def make_template(source: str, content: str) -> str:
    """One raw line → its template, using the source's own rules."""
    return TEMPLATERS.get(source, _mask)(content)


def add_templates(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `template` column to a stage-1 table."""
    df["template"] = [make_template(s, c) for s, c in zip(df["source"], df["content"])]
    return df


def template_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per source: how many lines, how many distinct templates. Goal: distinct_% close to 0."""
    t = df.groupby("source")["template"].agg(lines="size", templates="nunique")
    t["distinct_%"] = (100 * t["templates"] / t["lines"]).round(2)
    return t


# ----- audit (intranet_audit, fileshare_audit) -----
_AUDIT_HEAD = re.compile(r"msg=audit\([^)]*\):\s*")                  # "msg=audit(1643467140.459:3371): "
_ACCT       = re.compile(r'acct="(?!root")[^"]*"')                   # acct="gmarsh" → acct=<USER>, keeps acct="root"


def _tpl_audit(line: str) -> str:
    """Linux audit: 'type=USER_ACCT msg=audit(...): pid=… uid=0 … acct="root" exe="/usr/sbin/cron" … res=success'."""
    s = _AUDIT_HEAD.sub("", line)
    s = _ROOT_UID.sub(r"\1=root", s)       # uid=0 → uid=root (before _mask turns it into <NUM>)
    s = _ACCT.sub("acct=<USER>", s)
    return _mask(s)


# ----- VPN -----
_VPN_HEAD  = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\s+")  # "2022-01-29 14:37:00 "
_VPN_USER  = re.compile(r"\b[\w.-]+/<IP>")                           # "gmarsh/<IP>"   → "<USER>/<IP>"
_VPN_USER2 = re.compile(r"\[[a-z][\w.-]*\]")                         # "[mthomas]"     → "[<USER>]"  ([AF_INET] is uppercase → kept)


def _tpl_vpn(line: str) -> str:
    """OpenVPN: '2022-01-29 14:37:00 gmarsh/10.0.0.5:35057 VERIFY KU OK' → '<USER>/<IP> VERIFY KU OK'."""
    s = _VPN_HEAD.sub("", line)
    s = _IP.sub("<IP>", s)                 # IPs first, so the user patterns can find "name/<IP>"
    s = _VPN_USER.sub("<USER>/<IP>", s)
    s = _VPN_USER2.sub("[<USER>]", s)
    return _mask(s)


# ----- CPU (monitoring) -----
_CPU_TOTAL = re.compile(r"system\.cpu\.total\.pct=([\d.]+)")


def _tpl_cpu(line: str) -> str:
    """CPU reading → 'cpu low' / 'cpu high' / 'cpu full'. The exact numbers go into the numeric features (Part 4)."""
    m = _CPU_TOTAL.search(line)
    if not m:
        return "cpu ?"
    total = float(m.group(1))
    return "cpu full" if total >= 0.9 else "cpu high" if total >= 0.5 else "cpu low"



# ----- apache access -----
_APACHE_ACCESS = re.compile(r'"(?P<method>[A-Z]+) (?P<path>\S+)[^"]*" (?P<status>\d{3}) \S+ "[^"]*" "(?P<ua>[^"]*)"')
_BRACKETS      = re.compile(r"\[[^\]]*\]")          # "[29/Jan/2022:14:39:01 +0000]" (for lines that don't match above)

# (text to look for in the user agent, family name). ORDER MATTERS: first match wins.
_UA_FAMILIES = [
    ("wpscan",         "wpscan"),
    ("msie",           "msie"),            # dirb's default user agent: Internet Explorer 6
    ("headlesschrome", "headless-chrome"), # before "chrome": a HeadlessChrome UA also contains "Chrome"
    ("chrome",         "chrome"),          # before "safari": a Chrome UA also contains "Safari"
    ("firefox",        "firefox"),
    ("safari",         "safari"),
    ("curl",           "curl"),
    ("wget",           "wget"),
    ("python",         "python"),
]


def _ua_family(ua: str) -> str:
    """'Mozilla/5.0 (…) HeadlessChrome/97.0…' → 'headless-chrome'. Unknown → 'other', missing → 'none'."""
    if ua in ("", "-"):
        return "none"
    low = ua.lower()
    for needle, family in _UA_FAMILIES:
        if needle in low:
            return family
    return "other"


def _path_shape(path: str) -> str:
    """'/wp-content/plugins/x/y.js?ver=1.2' → '/wp-content/*.js'. Keeps the first folder and the file type."""
    parts = [p for p in path.split("?", 1)[0].split("/") if p]
    if not parts:
        return "/"
    shape = "/" + parts[0]
    if len(parts) > 1:
        shape += "/*"
        if "." in parts[-1]:
            shape += "." + parts[-1].rsplit(".", 1)[1].lower()
    return shape


def _tpl_apache_access(line: str) -> str:
    """Apache access line → 'apache: <method> <path shape> <status> <client family>'."""
    m = _APACHE_ACCESS.search(line)
    if not m:                                        # unusual line (e.g. '"-" 408'): generic fallback
        return "apache: " + _mask(_BRACKETS.sub("", line))
    return f"apache: {m['method']} {_path_shape(m['path'])} {m['status']} {_ua_family(m['ua'])}"


# ----- apache error -----
_APACHE_ERR_DATE = re.compile(r"^\[[^\]]*\]\s*")              # "[Fri Jan 28 10:26:53.058430 2022] "
_APACHE_ERR_PID  = re.compile(r"\[pid \d+(?::tid \d+)?\]\s*") # "[pid 22397] "
_APACHE_CLIENT   = re.compile(r"\[client [^\]]*\]")            # "[client 10.0.0.5:44386]"
_PATH            = re.compile(r"(?:/[\w.~-]+)+/?")             # "/var/www/html/index.php"


def _tpl_apache_error(line: str) -> str:
    """'[date] [php7:warn] [pid 1] [client …] PHP Warning: scandir(/var/www/x): failed …' → '[php7:warn] [client] PHP Warning: scandir(<PATH>): failed …'."""
    s = _APACHE_ERR_DATE.sub("", line)
    s = _APACHE_ERR_PID.sub("", s)
    s = _APACHE_CLIENT.sub("[client]", s)
    s = _PATH.sub("<PATH>", s)
    return _mask(s)


# ------ helper -----
# Look at the result: most frequent templates for one source, with an example raw line
def top_templates(df, source, n=15):
    d = df[df["source"] == source]
    return (d.groupby("template")
            .agg(count=("template", "size"), attacks=("attack", "sum"), example=("content", "first"))
            .sort_values("count", ascending=False)
            .head(n))



# -------------------- Templates ------------------
TEMPLATERS = {
    "firewall_dns":    _tpl_dns,
    "intranet_auth":   _tpl_syslog,
    "intranet_audit":  _tpl_audit,
    "fileshare_audit": _tpl_audit,
    "vpn":             _tpl_vpn,
    "intranet_cpu":    _tpl_cpu,
    "apache_access":   _tpl_apache_access,
    "apache_error":    _tpl_apache_error,
}










# ------- 3. Vocabulary: (source, template) → ID ------------------------------

OTHER = "<OTHER>"


@dataclass
class Vocabulary:
    """(source, value) → integer ID, built from TRAINING lines only, for one column ('template' or 'group').
    IDs 0..7 are the per-source <OTHER> buckets (rare or never-seen values); real values follow."""
    ids: dict[tuple[str, str], int]
    column: str = "template"

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def other_ids(self) -> set[int]:
        """The IDs of the <OTHER> buckets."""
        return {i for (_, t), i in self.ids.items() if t == OTHER}

    def names(self) -> list[str]:
        """Readable name of every ID: names()[i] = 'source | template'."""
        out = [""] * len(self.ids)
        for (s, t), i in self.ids.items():
            out[i] = f"{s} | {t}"
        return out

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        """Template ID for every line. Unknown (source, template) → that source's <OTHER> ID."""
        return np.array(
            [self.ids.get((s, t), self.ids[(s, OTHER)]) for s, t in zip(df["source"], df[self.column])],
            dtype=np.int32,
        )


def build_vocab(train: pd.DataFrame, column: str = "template", min_count: int = 3) -> Vocabulary:
    """Vocabulary for one column: one <OTHER> per source, then every value seen ≥ min_count times in train."""
    ids = {(src.name, OTHER): i for i, src in enumerate(SOURCES)}
    counts = train.groupby(["source", column]).size()
    for (s, v), n in counts.items():
        if n >= min_count:
            ids[(s, v)] = len(ids)
    return Vocabulary(ids, column)


def coverage_report(df: pd.DataFrame, vocab: Vocabulary) -> pd.DataFrame:
    """% of lines that fall into <OTHER>, per source and split. Low in train/val = good coverage."""
    is_other = np.isin(vocab.encode(df), list(vocab.other_ids))
    return (df.assign(other=is_other)
              .pivot_table(index="source", columns="split", values="other", aggfunc="mean")
              .mul(100).round(2))





# ------- 3b. Groups: coarse event families -----------------------------------
# A template never seen in training usually still belongs to a KNOWN family:
# dirb's 'apache: GET /tasks 404 msie' is new, but the family 'apache: GET 404' is known → its volume is the signal.

_AUDIT_TYPE    = re.compile(r"type=(\S+)")
_AUDIT_EXE     = re.compile(r'exe="?([^"\s]+)')
_PROGRAM       = re.compile(r"^\S+ ([\w.-]+):")         # "intranet-server sudo: …" → "sudo"
_ERR_MODULE    = re.compile(r"^\[([^\]]+)\]")           # "[php7:warn] …"           → "php7:warn"


def _grp_apache_access(t: str) -> str:
    w = t.split()                                       # ['apache:', 'GET', '/tasks', '404', 'msie']
    return f"apache: {w[1]} {w[3]}" if len(w) == 5 else "apache: unparsed"


def _grp_apache_error(t: str) -> str:
    m = _ERR_MODULE.search(t)
    return f"apache_error: {m[1] if m else '?'}"


def _grp_audit(t: str) -> str:
    typ, exe = _AUDIT_TYPE.search(t), _AUDIT_EXE.search(t)
    program = exe[1].rsplit("/", 1)[-1] if exe else "-"          # "/usr/sbin/cron" → "cron"
    return f"audit: {typ[1] if typ else '?'} {program}"


def _grp_auth(t: str) -> str:
    m = _PROGRAM.search(t)
    return f"auth: {m[1] if m else '?'}"


def _grp_dns(t: str) -> str:
    w = t.split()                                       # ['dnsmasq:', 'reply', '<DOMAIN>', 'is', 'NXDOMAIN']
    return f"dns: {w[1]}" if len(w) > 1 else "dns: ?"


def _grp_vpn(t: str) -> str:
    words = [w for w in t.split() if "<IP>" not in w and "<USER>" not in w]
    return "vpn: " + " ".join(words[:2])


GROUPERS = {
    "apache_access":   _grp_apache_access,
    "apache_error":    _grp_apache_error,
    "intranet_audit":  _grp_audit,
    "fileshare_audit": _grp_audit,
    "intranet_auth":   _grp_auth,
    "firewall_dns":    _grp_dns,
    "vpn":             _grp_vpn,
    "intranet_cpu":    lambda t: t,                     # 'cpu low/high/full' is already coarse
}


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `group` column (coarse event family), computed from the `template` column."""
    df["group"] = [GROUPERS.get(s, lambda t: t.split()[0] if t else "?")(t)
                   for s, t in zip(df["source"], df["template"])]
    return df










# ------- 4. Windows -> count vectors (AE, VAE input) ---------------------------

@dataclass
class Windows:
    """The timeline cut into fixed windows. Row i of every table/array = window i."""
    meta:   pd.DataFrame            # start, split, lines, attack_lines, attack (0/1)
    steps:  pd.DataFrame            # attack lines per attack step (one column per step)
    blocks: dict[str, np.ndarray]   # feature blocks: 'template', 'group' (counts), 'cpu' (mean, max)

    def __len__(self) -> int:
        return len(self.meta)

    def X(self, use: tuple[str, ...] = ("template", "group", "cpu")) -> np.ndarray:
        """Model input: the chosen feature blocks side by side → shape (n_windows, n_features)."""
        return np.hstack([self.blocks[b] for b in use]).astype(np.float32)

    def mask(self, split: str, benign_only: bool = False) -> np.ndarray:
        """True for the windows of one split ('train'/'val'/'test'); optionally only attack-free ones."""
        m = (self.meta["split"] == split).to_numpy()
        if benign_only:
            m = m & (self.meta["attack"] == 0).to_numpy()
        return m


def _count(window_idx: np.ndarray, ids: np.ndarray, n_windows: int, n_ids: int) -> np.ndarray:
    """counts[w, i] = number of lines that fall in window w and have ID i."""
    counts = np.zeros((n_windows, n_ids), dtype=np.float32)
    np.add.at(counts, (window_idx, ids), 1)
    return counts


def build_windows(df: pd.DataFrame, vocab: Vocabulary, group_vocab: Vocabulary,
                  split: Split, freq: str = "1min") -> Windows:
    """Cut the timeline into `freq` windows (empty ones included) and describe each with numbers + labels."""
    start = pd.Timestamp(split.train[0], tz="UTC")
    end   = pd.Timestamp(split.test[1], tz="UTC")
    starts = pd.date_range(start, end, freq=freq, inclusive="left")    # every window start, e.g. each minute

    df = df[(df["datetime"] >= start) & (df["datetime"] < end)]
    w = ((df["datetime"] - start) // pd.Timedelta(freq)).to_numpy()   # window number of every line
    n = len(starts)

    # --- features ---
    template_counts = _count(w, vocab.encode(df), n, len(vocab))
    group_counts    = _count(w, group_vocab.encode(df), n, len(group_vocab))
    cpu = (df.assign(w=w).groupby("w")["cpu_total"].agg(["mean", "max"])
             .reindex(range(n))      # one row per window, NaN where no line at all
             .ffill()                # no reading this minute → last known value
             .fillna(0.0))           # before the very first reading

    # --- labels (evaluation only) ---
    meta = pd.DataFrame({"start": starts, "split": assign_split(pd.Series(starts), split).to_numpy()})
    meta["lines"] = template_counts.sum(axis=1).astype(int)
    meta["attack_lines"] = np.bincount(w, weights=df["attack"].to_numpy(), minlength=n).astype(int)
    meta["attack"] = (meta["attack_lines"] > 0).astype("int8")

    exploded = df.assign(w=w)[["w", "labels"]].dropna().explode("labels", ignore_index=True)
    steps = pd.crosstab(exploded["w"], exploded["labels"]).reindex(range(n), fill_value=0)

    return Windows(meta, steps, {"template": template_counts,
                                 "group": group_counts,
                                 "cpu": cpu.to_numpy(np.float32)})



# ------- 5. Sequences → LSTM input --------------------------------------------

@dataclass
class Sequences:
    """DeepLog-style samples: the last `h` event IDs of ONE source → the event that came next.
    Row i of X, y and meta = sample i. Sequences never mix sources."""
    X:    np.ndarray        # (n_samples, h) int32: the history (h event IDs, oldest first)
    y:    np.ndarray        # (n_samples,)   int32: the event that actually came next
    meta: pd.DataFrame      # per sample: source, split, window (minute of the next event), attack (0/1)

    def __len__(self) -> int:
        return len(self.y)

    def mask(self, split: str, benign_only: bool = False) -> np.ndarray:
        """True for the samples of one split; optionally only samples without any attack line."""
        m = (self.meta["split"] == split).to_numpy()
        if benign_only:
            m = m & (self.meta["attack"] == 0).to_numpy()
        return m


def build_sequences(df: pd.DataFrame, vocab: Vocabulary, split: Split,
                    h: int = 10, freq: str = "1min") -> Sequences:
    """Per source: slide over its events in time order; each position gives (last h events → next event).
    `vocab` decides the events: template vocabulary (fine) or group vocabulary (coarse)."""
    start = pd.Timestamp(split.train[0], tz="UTC")
    end   = pd.Timestamp(split.test[1], tz="UTC")
    df = df[(df["datetime"] >= start) & (df["datetime"] < end)]

    ids     = vocab.encode(df)                                              # event ID of every line
    window  = ((df["datetime"] - start) // pd.Timedelta(freq)).to_numpy()  # same minute numbering as Part 4
    attack  = df["attack"].to_numpy()
    splits  = assign_split(df["datetime"], split).to_numpy()
    sources = df["source"].to_numpy()

    Xs, ys, metas = [], [], []
    for src in pd.unique(sources):
        rows = np.flatnonzero(sources == src)            # this source's lines, still in time order
        if len(rows) <= h:
            continue
        slices = np.lib.stride_tricks.sliding_window_view(ids[rows], h + 1)                  # (n, h+1)
        any_attack = np.lib.stride_tricks.sliding_window_view(attack[rows], h + 1).max(axis=1)
        nxt = rows[h:]                                    # the "next" line of every sample
        Xs.append(slices[:, :h])
        ys.append(slices[:, h])
        metas.append(pd.DataFrame({"source": src, "split": splits[nxt],
                                   "window": window[nxt], "attack": any_attack.astype("int8")}))

    return Sequences(np.concatenate(Xs).astype(np.int32),
                     np.concatenate(ys).astype(np.int32),
                     pd.concat(metas, ignore_index=True))



# ------- 6. One silo's features: build once, save, load everywhere -------------

def _vocab_to_json(vocab: Vocabulary) -> dict:
    return {"column": vocab.column, "ids": [[s, v, i] for (s, v), i in vocab.ids.items()]}


def _vocab_from_json(data: dict) -> Vocabulary:
    return Vocabulary({(s, v): i for s, v, i in data["ids"]}, data["column"])


class AITFeatures:
    """All model inputs of one silo (stage 2), built from its stage-1 parquet.

    Usage:
        feats = AITFeatures("shaw").build()     # templates → vocabularies → windows → sequences   (~1 min)
        feats.save()                            # → datasets/processed/ait/features/shaw/
        feats = AITFeatures("shaw").load()      # later sessions, notebooks 05/06                   (seconds)

    Rebuild + save after changing any rule (templates, groups, split…): saved features are otherwise stale.
    """

    def __init__(self, silo: str, split: Split | None = None, freq: str = "1min", h: int = 10, min_count: int = 3):
        self.silo = silo
        self.split = split or SPLITS[silo]
        self.freq, self.h, self.min_count = freq, h, min_count
        self.vocab: Vocabulary | None = None
        self.group_vocab: Vocabulary | None = None
        self.windows: Windows | None = None
        self.seq: dict[str, Sequences] = {}          # "template" / "group" → Sequences

    @property
    def out_dir(self) -> Path:
        return FEATURES_ROOT / self.silo

    def build(self) -> "AITFeatures":
        """Stage-1 table → split → templates, groups → vocabularies (train only) → windows + sequences."""
        df = AITSilo(self.silo).load()
        df["split"] = assign_split(df["datetime"], self.split)
        df = add_groups(add_templates(df))

        train = df[df["split"] == "train"]
        self.vocab       = build_vocab(train, "template", self.min_count)
        self.group_vocab = build_vocab(train, "group", self.min_count)

        self.windows = build_windows(df, self.vocab, self.group_vocab, self.split, self.freq)
        self.seq = {"template": build_sequences(df, self.vocab, self.split, self.h, self.freq),
                    "group":    build_sequences(df, self.group_vocab, self.split, self.h, self.freq)}
        return self

    def save(self) -> Path:
        if self.windows is None:
            raise RuntimeError("Nothing to save. Call build() first.")
        d = self.out_dir
        d.mkdir(parents=True, exist_ok=True)

        config = {"silo": self.silo, "split": asdict(self.split), "freq": self.freq, "h": self.h,
                  "min_count": self.min_count,
                  "vocab": _vocab_to_json(self.vocab), "group_vocab": _vocab_to_json(self.group_vocab)}
        (d / "config.json").write_text(json.dumps(config, indent=2))

        self.windows.meta.to_parquet(d / "windows_meta.parquet")
        self.windows.steps.to_parquet(d / "windows_steps.parquet")
        np.savez_compressed(d / "windows_blocks.npz", **self.windows.blocks)
        for name, s in self.seq.items():
            np.savez_compressed(d / f"seq_{name}.npz", X=s.X, y=s.y)
            s.meta.to_parquet(d / f"seq_{name}_meta.parquet")

        mb = sum(f.stat().st_size for f in d.iterdir()) / 1e6
        print(f"saved → {d}  ({mb:.1f} MB)")
        return d

    def load(self) -> "AITFeatures":
        d = self.out_dir
        if not (d / "config.json").exists():
            raise FileNotFoundError(f"{d} not found. Run AITFeatures('{self.silo}').build().save() first.")

        cfg = json.loads((d / "config.json").read_text())
        self.split = Split(**{k: tuple(v) for k, v in cfg["split"].items()})
        self.freq, self.h, self.min_count = cfg["freq"], cfg["h"], cfg["min_count"]
        self.vocab       = _vocab_from_json(cfg["vocab"])
        self.group_vocab = _vocab_from_json(cfg["group_vocab"])

        blocks = np.load(d / "windows_blocks.npz")
        self.windows = Windows(pd.read_parquet(d / "windows_meta.parquet"),
                               pd.read_parquet(d / "windows_steps.parquet"),
                               {k: blocks[k] for k in blocks.files})
        self.seq = {}
        for name in ("template", "group"):
            arr = np.load(d / f"seq_{name}.npz")
            self.seq[name] = Sequences(arr["X"], arr["y"], pd.read_parquet(d / f"seq_{name}_meta.parquet"))
        return self












# ---- end