from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import ezdxf


# -----------------------------
# CONFIG (EDIT THESE ONLY)
# -----------------------------

# Your DWG input
DWG_PATH = Path(r"D:\Projects\jack_rag\files\E1-Ex.dwg")

# Where you want outputs
OUT_DIR = Path(r"D:\Projects\jack_rag\output")

# Path to ODA File Converter EXE (adjust after install)
# Common locations:
#   C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe
#   C:\Program Files (x86)\ODA\ODAFileConverter\ODAFileConverter.exe
ODA_EXE = Path(r"D:\Program Files\ODA\ODAFileConverter 26.12.0\ODAFileConverter.exe")

# DWG version setting for output (ODA needs a target DXF/DWG version string sometimes)
# If your ODAFileConverter doesn't require this, we'll ignore it.
ODA_OUT_VERSION = None  # e.g. "ACAD2018" or "ACAD2013" if needed by your install

# -----------------------------
# END CONFIG
# -----------------------------


@dataclass
class TextItem:
    text: str
    x: float
    y: float
    layout: str
    entity_type: str
    layer: str


def _flatten_mtext(s: str) -> str:
    # MTEXT can contain formatting codes. This keeps it simple.
    # If you want better, we can add a small MTEXT formatter later.
    return " ".join(s.replace("\\P", "\n").split())


def extract_text_from_layout(layout) -> List[TextItem]:
    items: List[TextItem] = []
    lname = layout.name

    for e in layout:
        dxftype = e.dxftype()
        layer = getattr(e.dxf, "layer", "")

        if dxftype == "TEXT":
            txt = (e.dxf.text or "").strip()
            if not txt:
                continue
            x, y = float(e.dxf.insert.x), float(e.dxf.insert.y)
            items.append(TextItem(txt, x, y, lname, "TEXT", layer))

        elif dxftype == "MTEXT":
            raw = e.text or ""
            txt = _flatten_mtext(raw).strip()
            if not txt:
                continue
            # MTEXT uses insert as well
            x, y = float(e.dxf.insert.x), float(e.dxf.insert.y)
            items.append(TextItem(txt, x, y, lname, "MTEXT", layer))

    return items


def find_oda_converter(oda_exe: Path) -> Path:
    if oda_exe.exists():
        return oda_exe

    # fallback: search PATH
    found = shutil.which(oda_exe.name)
    if found:
        return Path(found)

    raise FileNotFoundError(
        f"ODA converter not found at {oda_exe} and not in PATH. "
        f"Fix ODA_EXE in the script."
    )


def run_oda_convert_dwg_to_dxf(oda_exe: Path, dwg_path: Path, out_dir: Path) -> Path:
    """
    ODAFileConverter.exe is typically invoked like:
      ODAFileConverter.exe <inputFolder> <outputFolder> <outVer> <outType> <recurse> <audit> <inputFilter>
    BUT the exact signature varies slightly by build.

    So this function uses a conservative approach:
    - Convert by placing the DWG into a temp input folder and converting the folder.
    - Output DXF into OUT_DIR/dxf/
    """
    if not dwg_path.exists():
        raise FileNotFoundError(f"DWG not found: {dwg_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_in = out_dir / "_oda_in"
    tmp_out = out_dir / "_oda_out"
    tmp_in.mkdir(parents=True, exist_ok=True)
    tmp_out.mkdir(parents=True, exist_ok=True)

    # Copy DWG into temp input folder (ODA works folder-based)
    in_copy = tmp_in / dwg_path.name
    if in_copy.resolve() != dwg_path.resolve():
        shutil.copy2(dwg_path, in_copy)

    # Build command (most common ODAFileConverter CLI)
    # outVer: choose something safe; if your build ignores it, fine.
    out_ver = "ACAD2018"
    if ODA_OUT_VERSION:
        out_ver = ODA_OUT_VERSION

    cmd = [
        str(oda_exe),
        str(tmp_in),
        str(tmp_out),
        out_ver,
        "DXF",
        "0",  # recurse: 0/1
        "1",  # audit: 0/1
        "*.dwg",
    ]

    # Run conversion
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ODA conversion failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}\n"
        )

    # Find the produced DXF
    # ODA usually mirrors name and swaps extension
    expected = tmp_out / dwg_path.with_suffix(".dxf").name
    if expected.exists():
        return expected

    # Otherwise search for any DXF in output
    dxfs = list(tmp_out.rglob("*.dxf"))
    if len(dxfs) == 1:
        return dxfs[0]
    if not dxfs:
        raise FileNotFoundError(
            "ODA conversion reported success but no DXF was found in output.\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n"
        )

    # Multiple outputs: pick matching stem if possible
    for dxf in dxfs:
        if dxf.stem.lower() == dwg_path.stem.lower():
            return dxf
    return dxfs[0]


def write_layout_jsonl(items: List[TextItem], out_path: Path, source_doc: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            rec: Dict[str, Any] = {
                "source_doc": source_doc,
                "layout": it.layout,          # <-- this is your "sheet"
                "entity_type": it.entity_type,
                "layer": it.layer,
                "text": it.text,
                "x": it.x,
                "y": it.y,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    oda = find_oda_converter(ODA_EXE)
    dxf_path = run_oda_convert_dwg_to_dxf(oda, DWG_PATH, OUT_DIR)

    # Load DXF
    doc = ezdxf.readfile(dxf_path)

    # Enumerate layouts
    layout_names = [lay.name for lay in doc.layouts]
    print("Layouts found:")
    for name in layout_names:
        print(f"  - {name}")

    # Extract per-layout text
    source_doc = str(DWG_PATH)
    out_root = OUT_DIR / "jsonl_by_layout"

    total = 0
    for lay in doc.layouts:
        items = extract_text_from_layout(lay)
        total += len(items)

        safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in lay.name)
        out_path = out_root / f"{DWG_PATH.stem}__{safe_name}.text.jsonl"
        write_layout_jsonl(items, out_path, source_doc)

        print(f"{lay.name}: {len(items)} text entities -> {out_path}")

    print(f"DXF: {dxf_path}")
    print(f"Total text entities extracted: {total}")


if __name__ == "__main__":
    main()