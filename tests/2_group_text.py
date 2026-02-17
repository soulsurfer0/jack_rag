from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
from sklearn.cluster import DBSCAN


# -----------------------------
# >>>>>> DEFINE YOUR FILE HERE
# -----------------------------
in_path = Path(r"E1-Ex.text.jsonl")
# -----------------------------


@dataclass
class Node:
    text: str
    x: float
    y: float


def load_nodes(jsonl_path: Path) -> List[Node]:
    nodes: List[Node] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = (r.get("text") or "").strip()
            if not t:
                continue
            nodes.append(Node(text=t, x=float(r["x"]), y=float(r["y"])))
    return nodes


def robust_line_tol(nodes: List[Node]) -> float:
    ys = np.array(sorted(n.y for n in nodes), dtype=np.float64)
    if len(ys) < 10:
        return 3.0
    diffs = np.diff(ys)
    diffs = diffs[(diffs > 0)]
    if len(diffs) == 0:
        return 3.0
    # slightly tighter than before to reduce accidental line merges
    return float(np.percentile(diffs, 55) * 1.1)


def group_into_lines(nodes: List[Node], line_tol: float) -> List[Dict[str, Any]]:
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
        text = " ".join(n.text for n in ln_sorted)
        xs = [n.x for n in ln_sorted]
        ys = [n.y for n in ln_sorted]

        out.append({
            "text": text,
            "x0": float(min(xs)),
            "x1": float(max(xs)),
            "y": float(np.mean(ys)),
            "n_nodes": len(ln_sorted),
        })

    return out


def cluster_lines_into_blocks(lines: List[Dict[str, Any]], source_file: str) -> List[Dict[str, Any]]:
    """
    Cluster lines into blocks using DBSCAN on line centroids.

    Changes made:
      - eps reduced from scale*0.04 to scale*0.010 (less over-merging)
      - min_samples increased from 3 to 5 (less bridging)
      - source_file metadata added to each block
    """
    if not lines:
        return []

    centers = np.array(
        [[(l["x0"] + l["x1"]) / 2.0, l["y"]] for l in lines],
        dtype=np.float64
    )

    x_span = float(np.percentile(centers[:, 0], 95) - np.percentile(centers[:, 0], 5))
    y_span = float(np.percentile(centers[:, 1], 95) - np.percentile(centers[:, 1], 5))
    scale = max(x_span, y_span, 1.0)

    eps = scale * 0.010  # <<<< MAIN FIX: reduce over-merging
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(centers)  # <<<< MAIN FIX: reduce bridging

    blocks: List[Dict[str, Any]] = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue

        idx = np.where(labels == lab)[0]
        cluster_lines = [lines[i] for i in idx]
        cluster_lines.sort(key=lambda l: (l["y"], l["x0"]))

        block_text = "\n".join(l["text"] for l in cluster_lines)

        x0 = min(l["x0"] for l in cluster_lines)
        x1 = max(l["x1"] for l in cluster_lines)
        y0 = min(l["y"] for l in cluster_lines)
        y1 = max(l["y"] for l in cluster_lines)

        blocks.append({
            "source_file": source_file,  # <<<< NEW: provenance / pseudo-sheet metadata
            "block_id": int(lab),
            "text": block_text,
            "bbox": [float(x0), float(y0), float(x1), float(y1)],
            "n_lines": len(cluster_lines),
        })

    return blocks


def main():
    if not in_path.exists():
        raise FileNotFoundError(f"File not found: {in_path}")

    source_file = str(in_path)

    nodes = load_nodes(in_path)
    lt = robust_line_tol(nodes)
    lines = group_into_lines(nodes, line_tol=lt)
    blocks = cluster_lines_into_blocks(lines, source_file=source_file)

    lines_path = in_path.with_suffix(".lines.jsonl")
    blocks_path = in_path.with_suffix(".blocks.jsonl")

    with lines_path.open("w", encoding="utf-8") as f:
        for r in lines:
            # optionally include provenance on lines too if you want
            r2 = dict(r)
            r2["source_file"] = source_file
            f.write(json.dumps(r2, ensure_ascii=False) + "\n")

    with blocks_path.open("w", encoding="utf-8") as f:
        for r in blocks:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Nodes:  {len(nodes)}")
    print(f"Line tol: {lt:.4f}")
    print(f"Lines:  {len(lines)}")
    print(f"Blocks: {len(blocks)}")
    print("Output files:")
    print(lines_path)
    print(blocks_path)


if __name__ == "__main__":
    main()
