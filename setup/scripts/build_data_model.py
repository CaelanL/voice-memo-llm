#!/usr/bin/env python3
"""
Build the final data model from processed data.

Consolidates all data into data-model/ directory:
- memos.json (with threading)
- summaries.json (monthly + topics + overall)
- embeddings.json

Usage:
    python build_data_model.py
"""

import json
import shutil
from pathlib import Path

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "data-model"

# Source files
MEMOS_FILE = DATA_DIR / "enriched_memos.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.json"
MONTHLY_FILE = DATA_DIR / "summaries" / "monthly.json"
TOPICS_FILE = DATA_DIR / "summaries" / "topics.json"
OVERALL_FILE = DATA_DIR / "summaries" / "overall.json"

# Output files
OUT_MEMOS = OUTPUT_DIR / "memos.json"
OUT_SUMMARIES = OUTPUT_DIR / "summaries.json"
OUT_EMBEDDINGS = OUTPUT_DIR / "embeddings.json"


def load_json(filepath: Path):
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(filepath: Path, data):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def add_threading(memos: list) -> list:
    """Add prev_memo and next_memo fields based on timestamp order."""
    # Sort by timestamp
    sorted_memos = sorted(memos, key=lambda m: m["timestamp"])

    # Create ID to index mapping
    id_to_idx = {m["id"]: i for i, m in enumerate(sorted_memos)}

    # Add threading
    for i, memo in enumerate(sorted_memos):
        memo["prev_memo"] = sorted_memos[i - 1]["id"] if i > 0 else None
        memo["next_memo"] = sorted_memos[i + 1]["id"] if i < len(sorted_memos) - 1 else None

    return sorted_memos


def build_summaries(monthly: dict, topics: dict, overall: dict) -> dict:
    """Combine all summaries into one structure."""
    return {
        "monthly": monthly,
        "topics": topics,
        "overall": overall
    }


def main():
    print("Building data model...")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load and process memos
    print("Loading memos...")
    memos = load_json(MEMOS_FILE)
    print(f"  Found {len(memos)} memos")

    print("Adding threading...")
    memos_with_threading = add_threading(memos)

    print(f"Saving to {OUT_MEMOS}...")
    save_json(OUT_MEMOS, memos_with_threading)

    # 2. Combine summaries
    print("Loading summaries...")
    monthly = load_json(MONTHLY_FILE)
    topics = load_json(TOPICS_FILE)
    overall = load_json(OVERALL_FILE)

    print(f"  Monthly: {len(monthly)} months")
    print(f"  Topics: {len(topics)} topics")
    print(f"  Overall: {len(overall)} speakers")

    summaries = build_summaries(monthly, topics, overall)
    print(f"Saving to {OUT_SUMMARIES}...")
    save_json(OUT_SUMMARIES, summaries)

    # 3. Copy embeddings
    print("Copying embeddings...")
    shutil.copy(EMBEDDINGS_FILE, OUT_EMBEDDINGS)

    # Summary
    print()
    print("=" * 50)
    print("DONE!")
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    print("Files created:")
    for f in OUTPUT_DIR.iterdir():
        size = f.stat().st_size / 1024 / 1024
        print(f"  {f.name}: {size:.2f} MB")


if __name__ == "__main__":
    main()
