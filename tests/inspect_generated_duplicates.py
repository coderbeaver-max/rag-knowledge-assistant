
import json
from pathlib import Path

SOURCE_PATH = Path("reports/handbook_extracted_text.txt")
REPORT_PATH = Path("reports/generated_chunk_duplicate_audit.json")

text = SOURCE_PATH.read_text(encoding="utf-8")
report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

groups = report["exact_duplicate_groups"]

print("Total duplicate groups:", len(groups))

# Inspect representative groups
for group in groups[:10]:
    print("\n" + "=" * 80)
    print("Chunk IDs:", group["chunk_ids"])
    print("Source positions:", group["start_indices"])

    start = group["start_indices"][0]
    content_length = 800

    print("\nFirst occurrence:")
    print(text[start:start + content_length])

    for position in group["start_indices"][1:]:
        print("\nRepeated occurrence at:", position)
        print(text[position:position + content_length])
