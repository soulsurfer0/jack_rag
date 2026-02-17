from pathlib import Path
import json

blocks_path = Path(r"E1-Ex.text.blocks.jsonl")

with blocks_path.open("r", encoding="utf-8") as f:
    for line in f:
        block = json.loads(line)
        text = block["text"]

        if "GENERAL NOTES" in text:
            print("----- FOUND GENERAL NOTES BLOCK -----")
            print(text)
            print("--------------------------------------")
