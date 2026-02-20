#!/usr/bin/env python3
"""
step_3_batch_text_blocks.py

Batch: *.clean.text.jsonl (per layout/sheet)  ->  lines + blocks jsonl
- Keeps metadata: dwg, layout, source_file
- Writes ALL outputs to OUT_DIR (NOT next to inputs)
- Produces:
    OUT_DIR/<layout>.lines.jsonl
    OUT_DIR/<layout>.blocks.jsonl
    OUT_DIR/ALL.blocks.jsonl
    OUT_DIR/batch_report.json

Expected input JSONL schema (per line/node) at minimum:
    {"text": "...", "x": <float>, "y": <float>}
Other fields are ignored.

Install deps (venv):
    pip install numpy scikit-learn
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.cluster import DBSCAN

# -----------------------------
# CONFIG
# -----------------------------
IN_DIR = Path(r"D:\Projects\jack_rag\output\cleaned")          # folder containing your *.clean.text.jsonl files
GLOB = "E1-Ex__*.clean.text.jsonl"                             # pattern for sheets + model
OUT_DIR = Path(r"D:\Projects\jack_rag\output\batched")         # all outputs go here
OUT_DIR.mkdir(parents=True, exist_ok=True)

# DBSCAN + grouping knobs
MIN_SAMPLES = 4                 # lower = more clusters, higher = more noise
EPS_SCALE = 0.020               # eps = scale * EPS_SCALE
MAX_BLOCK_CHARS = 12000         # safety cap
# -----------------------------


@dataclass(frozen=True)
class Node:
    text: str
    x: float
    y: float


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rows.append(json.loads(ln))
    return rows


def load_nodes(jsonl_path: Path) -> List[Node]:
    nodes: List[Node] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = (r.get("text") or "").strip()
            if not t:
                continue
            # robust parse; ignore bad rows instead of blowing up your batch
            try:
                x = float(r["x"])
                y = float(r["y"])
            except Exception:
                continue
            nodes.append(Node(text=t, x=x, y=y))
    return nodes


def extract_dwg_and_layout(file_path: Path) -> Tuple[str, str]:
    """
    From: E1-Ex__E1.clean.text.jsonl  -> dwg="E1-Ex", layout="E1"
          E1-Ex__Model.clean.text.jsonl -> dwg="E1-Ex", layout="Model"
    """
    name = file_path.name
    # dwg is everything before the "__"
    if "__" in name:
        dwg = name.split("__", 1)[0]
    else:
        dwg = file_path.stem
    # layout is between "__" and ".clean"
    m = re.search(r"__(.+?)\.clean\.text\.jsonl$", name, flags=re.IGNORECASE)
    layout = m.group(1) if m else file_path.stem
    return dwg, layout


def robust_line_tol(nodes: List[Node]) -> float:
    """
    Estimate a 'same line' tolerance in Y units.
    Many CAD exports have consistent y spacing but the scale can vary per file.
    """
    ys = np.array(sorted(n.y for n in nodes), dtype=np.float64)
    if len(ys) < 10:
        return 1.0
    diffs = np.diff(ys)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 1.0

    # Typical text baseline step is in the lower diff percentiles; ignore huge jumps.
    base = float(np.percentile(diffs, 35))
    if not np.isfinite(base) or base <= 0:
        base = float(np.median(diffs)) if len(diffs) else 1.0

    # Tolerance as a fraction of baseline step
    tol = base * 0.55
    # Guardrails
    tol = max(tol, 0.01)
    tol = min(tol, float(np.percentile(diffs, 60)) * 0.95) if len(diffs) else tol
    return float(max(tol, 0.01))


def group_into_lines(nodes: List[Node], line_tol: float) -> List[Dict[str, Any]]:
    """
    Group nodes into lines by Y proximity, then order by X.
    Output schema:
        {"text": "...", "x0":..., "x1":..., "y":..., "n_nodes":...}
    """
    if not nodes:
        return []

    nodes_sorted = sorted(nodes, key=lambda n: (n.y, n.x))

    lines: List[List[Node]] = []
    current: List[Node] = []
    current_y: float | None = None

    for n in nodes_sorted:
        if current_y is None:
            current = [n]
            current_y = n.y
            continue

        if abs(n.y - current_y) <= line_tol:
            current.append(n)
            # running mean for stability
            current_y = (current_y * (len(current) - 1) + n.y) / len(current)
        else:
            lines.append(current)
            current = [n]
            current_y = n.y

    if current:
        lines.append(current)

    out: List[Dict[str, Any]] = []
    for ln in lines:
        ln_sorted = sorted(ln, key=lambda n: n.x)
        text = " ".join(n.text for n in ln_sorted).strip()
        if not text:
            continue
        xs = [n.x for n in ln_sorted]
        ys = [n.y for n in ln_sorted]
        out.append(
            {
                "text": text,
                "x0": float(min(xs)),
                "x1": float(max(xs)),
                "y": float(np.mean(ys)),
                "n_nodes": int(len(ln_sorted)),
            }
        )
    return out


def _compute_scale(centers: np.ndarray) -> float:
    # centers[:,0]=x, centers[:,1]=y
    x_span = float(np.percentile(centers[:, 0], 95) - np.percentile(centers[:, 0], 5))
    y_span = float(np.percentile(centers[:, 1], 95) - np.percentile(centers[:, 1], 5))
    return max(x_span, y_span, 1.0)


def cluster_lines_into_blocks(
    *,
    lines: List[Dict[str, Any]],
    source_file: str,
    dwg: str,
    layout: str,
) -> List[Dict[str, Any]]:
    """
    Cluster line centroids into blocks using DBSCAN, then post-split by large vertical gaps.

    Output schema:
        {
          "dwg": "...",
          "layout": "...",
          "source_file": "...",
          "block_id": "lab.sub",
          "text": "...\n...",
          "bbox": [x0,y0,x1,y1],
          "n_lines": int
        }
    """
    if not lines:
        return []

    centers = np.array([[(l["x0"] + l["x1"]) / 2.0, l["y"]] for l in lines], dtype=np.float64)
    scale = _compute_scale(centers)

    eps = float(scale * EPS_SCALE)
    labels = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(centers)

    blocks: List[Dict[str, Any]] = []
    unique_labels = sorted(set(int(x) for x in labels.tolist()))
    for lab in unique_labels:
        if lab == -1:
            continue

        idx = np.where(labels == lab)[0]
        cluster_lines = [lines[int(i)] for i in idx]
        cluster_lines.sort(key=lambda l: (l["y"], l["x0"]))

        # ---- post-split: break a cluster into sub-blocks if it has big vertical gaps
        if len(cluster_lines) >= 4:
            ys = sorted(float(l["y"]) for l in cluster_lines)
            y_diffs = np.diff(ys)
            y_diffs = y_diffs[y_diffs > 0]
            if len(y_diffs):
                gap = float(np.percentile(y_diffs, 85) * 2.5)
                gap = max(gap, 1e-6)
            else:
                gap = float("inf")
        else:
            gap = float("inf")

        sub_blocks: List[List[Dict[str, Any]]] = []
        current = [cluster_lines[0]]
        for prev, cur in zip(cluster_lines, cluster_lines[1:]):
            if abs(float(cur["y"]) - float(prev["y"])) > gap:
                sub_blocks.append(current)
                current = [cur]
            else:
                current.append(cur)
        if current:
            sub_blocks.append(current)

        for si, group in enumerate(sub_blocks):
            group.sort(key=lambda l: (l["y"], l["x0"]))
            block_text = "\n".join(l["text"] for l in group).strip()
            if not block_text:
                continue
            if len(block_text) > MAX_BLOCK_CHARS:
                block_text = block_text[:MAX_BLOCK_CHARS] + "\n…[TRUNCATED]"

            x0 = min(float(l["x0"]) for l in group)
            x1 = max(float(l["x1"]) for l in group)
            y0 = min(float(l["y"]) for l in group)
            y1 = max(float(l["y"]) for l in group)

            blocks.append(
                {
                    "dwg": dwg,
                    "layout": layout,
                    "source_file": source_file,
                    "block_id": f"{int(lab)}.{si}",
                    "text": block_text,
                    "bbox": [float(x0), float(y0), float(x1), float(y1)],
                    "n_lines": int(len(group)),
                }
            )

    # stable order
    blocks.sort(key=lambda b: (b["layout"], float(b["bbox"][1]), float(b["bbox"][0])))
    return blocks


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    inputs = sorted(IN_DIR.glob(GLOB))
    if not inputs:
        raise FileNotFoundError(f"No inputs found: {IN_DIR} / {GLOB}")

    all_blocks: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "in_dir": str(IN_DIR),
        "glob": GLOB,
        "out_dir": str(OUT_DIR),
        "eps_scale": EPS_SCALE,
        "min_samples": MIN_SAMPLES,
        "files": [],
        "totals": {"nodes": 0, "lines": 0, "blocks": 0, "inputs": len(inputs)},
    }

    for p in inputs:
        dwg, layout = extract_dwg_and_layout(p)
        nodes = load_nodes(p)
        lt = robust_line_tol(nodes)
        lines = group_into_lines(nodes, line_tol=lt)
        blocks = cluster_lines_into_blocks(
            lines=lines,
            source_file=str(p),
            dwg=dwg,
            layout=layout,
        )

        # add provenance to lines too
        lines_out = []
        for r in lines:
            r2 = dict(r)
            r2["dwg"] = dwg
            r2["layout"] = layout
            r2["source_file"] = str(p)
            lines_out.append(r2)

        out_lines_path = OUT_DIR / f"{layout}.lines.jsonl"
        out_blocks_path = OUT_DIR / f"{layout}.blocks.jsonl"
        write_jsonl(out_lines_path, lines_out)
        write_jsonl(out_blocks_path, blocks)

        all_blocks.extend(blocks)

        report["files"].append(
            {
                "dwg": dwg,
                "layout": layout,
                "source_file": str(p),
                "nodes": len(nodes),
                "lines": len(lines),
                "blocks": len(blocks),
                "line_tol": float(lt),
                "out_lines": str(out_lines_path),
                "out_blocks": str(out_blocks_path),
            }
        )

        report["totals"]["nodes"] += int(len(nodes))
        report["totals"]["lines"] += int(len(lines))
        report["totals"]["blocks"] += int(len(blocks))

        print(f"[{layout}] nodes={len(nodes)} lines={len(lines)} blocks={len(blocks)} line_tol={lt:.4f}")

    # merged blocks
    merged_path = OUT_DIR / "ALL.blocks.jsonl"
    write_jsonl(merged_path, all_blocks)

    # report
    report_path = OUT_DIR / "batch_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nDONE")
    print(f"Inputs: {len(inputs)}")
    print(
        f"Totals: nodes={report['totals']['nodes']} "
        f"lines={report['totals']['lines']} "
        f"blocks={report['totals']['blocks']}"
    )
    print(f"Output dir: {OUT_DIR}")
    print(f"Merged blocks: {merged_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
