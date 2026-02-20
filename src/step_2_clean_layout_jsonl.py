from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# -----------------------------
# Data model
# -----------------------------
@dataclass(frozen=True)
class Node:
    text: str
    x: float
    y: float


# -----------------------------
# Text cleaning helpers
# -----------------------------
_CTRL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_WS_RE = re.compile(r"\s+")
# common CAD/PDF oddities / ligatures / weird dash characters
_TRANSLATIONS = str.maketrans({
    "\u00A0": " ",   # non-breaking space
    "\u2007": " ",   # figure space
    "\u202F": " ",   # narrow no-break space
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2212": "-",  # dashes
    "\u2018": "'", "\u2019": "'", "\u201C": '"', "\u201D": '"',  # quotes
})

def clean_text(raw: str) -> str:
    """
    Normalize and clean node text. The goal is:
      - remove control chars
      - normalize unicode (NFKC)
      - normalize whitespace
      - keep punctuation that matters (engineering notes have lots of it)
    """
    if raw is None:
        return ""

    s = str(raw)

    # normalize unicode first
    s = unicodedata.normalize("NFKC", s)

    # translate known weird spaces/dashes/quotes
    s = s.translate(_TRANSLATIONS)

    # remove control chars
    s = _CTRL_RE.sub("", s)

    # collapse whitespace
    s = _WS_RE.sub(" ", s).strip()

    return s


def non_alnum_ratio(s: str) -> float:
    if not s:
        return 1.0
    n = len(s)
    alnum = sum(ch.isalnum() for ch in s)
    return (n - alnum) / n


def looks_like_garbage(s: str) -> bool:
    """
    Heuristic filter. Tune thresholds as needed.
    Removes stuff like:
      - long runs of symbols
      - mostly non-alphanumeric (common in bad extracts)
      - extremely short noise tokens
    """
    if not s:
        return True

    # keep single-letter electrical abbreviations ONLY if they are meaningful
    # (G, N, etc. appear, but single letters are often noise)
    if len(s) == 1 and s.upper() not in {"G", "N", "R", "S", "T", "V", "A", "M"}:
        return True

    # very short and mostly punctuation
    if len(s) <= 2 and non_alnum_ratio(s) > 0.5:
        return True

    # mostly non-alphanumeric over a moderate length
    if len(s) >= 6 and non_alnum_ratio(s) >= 0.70:
        return True

    # repeated same char many times (-----, =====, etc.)
    if len(s) >= 8 and len(set(s)) <= 2:
        return True

    return False


# -----------------------------
# IO
# -----------------------------
def load_nodes_jsonl(path: Path) -> List[Node]:
    nodes: List[Node] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} line {i}: JSON decode error: {e}") from e

            t = clean_text(r.get("text", ""))
            if not t:
                continue

            try:
                x = float(r["x"])
                y = float(r["y"])
            except Exception as e:
                raise ValueError(f"{path} line {i}: missing/invalid x,y fields") from e

            nodes.append(Node(text=t, x=x, y=y))
    return nodes


def write_nodes_jsonl(path: Path, nodes: Iterable[Node], extra_meta: Dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = extra_meta or {}
    with path.open("w", encoding="utf-8") as f:
        for n in nodes:
            rec = {"text": n.text, "x": n.x, "y": n.y, **meta}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# -----------------------------
# Dedup / merge logic
# -----------------------------
def dedupe_nodes(nodes: List[Node], xy_round: int = 3) -> Tuple[List[Node], Dict[str, int]]:
    """
    1) Exact dedupe on rounded (x,y,text)
    2) If multiple texts land on same rounded (x,y), keep the "best" one:
         - longer text wins
         - lower non-alnum ratio wins (i.e., more readable)
    """
    stats = {
        "in_nodes": len(nodes),
        "dropped_garbage": 0,
        "dedup_exact": 0,
        "dedup_same_xy": 0,
        "out_nodes": 0,
    }

    # Drop garbage first (so we don't keep noise in a collision)
    kept: List[Node] = []
    for n in nodes:
        if looks_like_garbage(n.text):
            stats["dropped_garbage"] += 1
            continue
        kept.append(n)

    # Exact dedupe
    seen = set()
    tmp: List[Node] = []
    for n in kept:
        key = (round(n.x, xy_round), round(n.y, xy_round), n.text)
        if key in seen:
            stats["dedup_exact"] += 1
            continue
        seen.add(key)
        tmp.append(n)

    # Same (x,y) collision resolution
    by_xy: Dict[Tuple[float, float], Node] = {}
    for n in tmp:
        xy = (round(n.x, xy_round), round(n.y, xy_round))
        if xy not in by_xy:
            by_xy[xy] = n
            continue

        existing = by_xy[xy]
        # pick better candidate
        ex_score = (len(existing.text), -non_alnum_ratio(existing.text))
        n_score = (len(n.text), -non_alnum_ratio(n.text))
        if n_score > ex_score:
            by_xy[xy] = n
            stats["dedup_same_xy"] += 1
        else:
            stats["dedup_same_xy"] += 1

    out = list(by_xy.values())
    # stable sort for reproducibility
    out.sort(key=lambda n: (n.y, n.x, n.text))

    stats["out_nodes"] = len(out)
    return out, stats


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Clean per-layout CAD-extracted text nodes (.jsonl) and write to a separate output directory."
    )
    ap.add_argument("--in_dir", type=Path, required=True, help="Directory containing per-layout .jsonl files")
    ap.add_argument("--glob", type=str, default="*.text.jsonl", help="Glob pattern to match input files")
    ap.add_argument("--out_dir", type=Path, required=True, help="Directory to write cleaned outputs (NOT next to inputs)")
    ap.add_argument("--xy_round", type=int, default=3, help="Rounding precision for x,y dedupe")
    args = ap.parse_args()

    in_dir: Path = args.in_dir
    out_dir: Path = args.out_dir
    pattern: str = args.glob

    if not in_dir.exists():
        raise FileNotFoundError(f"in_dir not found: {in_dir}")

    files = sorted(in_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched {pattern} in {in_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Dict[str, int]] = {}

    for p in files:
        nodes = load_nodes_jsonl(p)
        cleaned, stats = dedupe_nodes(nodes, xy_round=args.xy_round)

        # output filename stays same but under out_dir
        out_path = out_dir / p.name.replace(".text.jsonl", ".clean.text.jsonl")

        # keep provenance (layout/sheet name inferred from filename)
        meta = {"source_file": str(p)}
        write_nodes_jsonl(out_path, cleaned, extra_meta=meta)

        report[p.name] = stats
        print(f"[OK] {p.name}: {stats['in_nodes']} -> {stats['out_nodes']}  (garbage {stats['dropped_garbage']}, "
              f"exact {stats['dedup_exact']}, same_xy {stats['dedup_same_xy']})")
        print(f"     wrote: {out_path}")

    report_path = out_dir / "clean_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nWrote report: {report_path}")


if __name__ == "__main__":
    main()
