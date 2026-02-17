from __future__ import annotations
import re
import json
from pathlib import Path
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
NS = {"svg": SVG_NS}

MATRIX_RE = re.compile(
    r"matrix\(\s*([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s*\)"
)

TRANSLATE_RE = re.compile(r"translate\(\s*([-\d.eE]+)(?:[,\s]+([-\d.eE]+))?\s*\)")

def parse_transform(transform: str | None) -> tuple[float, float]:
    """
    Return (tx, ty) for common SVG transforms.
    Handles:
      - matrix(a b c d e f)  -> tx=e, ty=f   (we ignore rotation/shear here)
      - translate(tx, ty)
    If rotation/shear exists, this will be approximate.
    """
    if not transform:
        return 0.0, 0.0

    transform = transform.strip()

    m = MATRIX_RE.search(transform)
    if m:
        # a,b,c,d,e,f
        e = float(m.group(5))
        f = float(m.group(6))
        return e, f

    t = TRANSLATE_RE.search(transform)
    if t:
        tx = float(t.group(1))
        ty = float(t.group(2) or 0.0)
        return tx, ty

    # Unknown transform type
    return 0.0, 0.0

def local_name(tag: str) -> str:
    # strip namespace
    if tag.startswith("{"):
        return tag.split("}", 1)[1]
    return tag

def iter_text_nodes(root: ET.Element):
    """
    DFS traversal, carrying accumulated (tx, ty).
    """
    stack: list[tuple[ET.Element, float, float]] = [(root, 0.0, 0.0)]

    while stack:
        node, acc_tx, acc_ty = stack.pop()

        tx, ty = parse_transform(node.attrib.get("transform"))
        cur_tx, cur_ty = acc_tx + tx, acc_ty + ty

        # If it's a <text> element, emit it
        if local_name(node.tag) == "text":
            text_content = "".join(node.itertext()).strip()
            if text_content:
                x = node.attrib.get("x")
                y = node.attrib.get("y")

                # Corel often writes x/y as numbers; sometimes lists
                def first_num(v):
                    if v is None:
                        return 0.0
                    v = v.strip()
                    if " " in v:
                        v = v.split()[0]
                    if "," in v:
                        v = v.split(",")[0]
                    return float(v)

                x0 = first_num(x)
                y0 = first_num(y)

                yield {
                    "text": text_content,
                    "x": x0 + cur_tx,
                    "y": y0 + cur_ty,
                    "raw_x": x,
                    "raw_y": y,
                }

        # push children
        children = list(node)
        for child in reversed(children):
            stack.append((child, cur_tx, cur_ty))

def main():
    svg_path = Path(r"E1-Ex.svg")  # <-- change
    out_path = svg_path.with_suffix(".text.jsonl")

    tree = ET.parse(svg_path)
    root = tree.getroot()

    rows = list(iter_text_nodes(root))

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Extracted {len(rows)} text nodes -> {out_path}")

if __name__ == "__main__":
    main()
