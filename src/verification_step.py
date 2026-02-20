from pathlib import Path
from collections import Counter
import json
import re

from pypdf import PdfReader


# -----------------------------
# DEFINE FILES
# -----------------------------
pdf_path = Path(r"D:\Projects\jack_rag\files\E1-Ex.pdf")  # <-- change on Windows
jsonl_path = Path(r"D:\Projects\jack_rag\output\cleaned\E1-Ex__E1.clean.text.jsonl")  # <-- change on Windows
# -----------------------------


def normalize_text(t: str) -> str:
    t = t.upper()
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def extract_pdf_page_text(pdf_path: Path, page_index: int = 0) -> str:
    reader = PdfReader(str(pdf_path))
    page = reader.pages[page_index]
    text = page.extract_text()
    return text or ""


def extract_jsonl_text(jsonl_path: Path) -> str:
    texts = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t = (r.get("text") or "").strip()
            if t:
                texts.append(t)
    return "\n".join(texts)


def token_set(text: str):
    text = normalize_text(text)
    tokens = re.findall(r"[A-Z0-9\-]+", text)
    return set(tokens)


def main():
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(jsonl_path)

    pdf_text = extract_pdf_page_text(pdf_path, page_index=0)
    jsonl_text = extract_jsonl_text(jsonl_path)

    print("\n================ PDF PAGE 1 TEXT (RAW) ================\n")
    print(pdf_text[:5000])  # truncate for sanity

    print("\n================ JSONL (E1) TEXT (RAW) ================\n")
    print(jsonl_text[:5000])  # truncate for sanity

    # Quantitative comparison
    pdf_tokens = token_set(pdf_text)
    json_tokens = token_set(jsonl_text)

    intersection = pdf_tokens & json_tokens

    print("\n================ TOKEN OVERLAP STATS ================\n")
    print("PDF unique tokens:", len(pdf_tokens))
    print("JSONL unique tokens:", len(json_tokens))
    print("Intersection size:", len(intersection))

    if pdf_tokens:
        print("Percent of PDF tokens found in JSONL:",
              round(100 * len(intersection) / len(pdf_tokens), 2), "%")

    print("\nSample overlapping tokens:")
    print(list(sorted(intersection))[:30])


if __name__ == "__main__":
    main()
