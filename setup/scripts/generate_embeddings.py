#!/usr/bin/env python3
"""
Generate embeddings for all memo summaries.

Uses OpenAI text-embedding-3-small model.

Usage:
    python generate_embeddings.py
    python generate_embeddings.py --reset  # Start fresh
"""

import argparse
import json
import logging
from pathlib import Path

from openai import OpenAI

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MEMOS_FILE = DATA_DIR / "enriched_memos.json"
EMBEDDINGS_FILE = DATA_DIR / "embeddings.json"
PROGRESS_FILE = DATA_DIR / "embeddings_progress.json"

MODEL = "text-embedding-3-small"
BATCH_SIZE = 100  # Process in batches


def load_json(filepath: Path):
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(filepath: Path, data):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f)


def load_progress():
    if PROGRESS_FILE.exists():
        return load_json(PROGRESS_FILE)
    return {"processed": [], "embeddings": {}}


def save_progress(progress):
    save_json(PROGRESS_FILE, progress)


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings for memo summaries")
    parser.add_argument("--reset", action="store_true", help="Reset progress and start fresh")
    args = parser.parse_args()

    client = OpenAI()

    # Load memos
    logger.info(f"Loading memos from {MEMOS_FILE}")
    memos = load_json(MEMOS_FILE)
    logger.info(f"Found {len(memos)} memos")

    # Handle reset
    if args.reset:
        progress = {"processed": [], "embeddings": {}}
        if PROGRESS_FILE.exists():
            PROGRESS_FILE.unlink()
        if EMBEDDINGS_FILE.exists():
            EMBEDDINGS_FILE.unlink()
        logger.info("Progress reset")
    else:
        progress = load_progress()
        logger.info(f"Resuming: {len(progress['processed'])} already done")

    processed_ids = set(progress["processed"])
    embeddings = progress["embeddings"]

    # Filter to unprocessed
    to_process = [(m["id"], m["metadata"]["summary"]) for m in memos if m["id"] not in processed_ids]
    logger.info(f"Memos to process: {len(to_process)}")

    if not to_process:
        logger.info("Nothing to process. Done!")
        return

    # Process in batches
    for i in range(0, len(to_process), BATCH_SIZE):
        batch = to_process[i:i + BATCH_SIZE]
        batch_ids = [b[0] for b in batch]
        batch_texts = [b[1] for b in batch]

        logger.info(f"Processing batch {i // BATCH_SIZE + 1} ({len(batch)} memos)")

        # Call API
        response = client.embeddings.create(
            model=MODEL,
            input=batch_texts
        )

        # Store results
        for j, embedding_obj in enumerate(response.data):
            memo_id = batch_ids[j]
            embeddings[memo_id] = embedding_obj.embedding
            processed_ids.add(memo_id)

        # Save progress after each batch
        progress["processed"] = list(processed_ids)
        progress["embeddings"] = embeddings
        save_progress(progress)

        logger.info(f"Batch complete. Total: {len(processed_ids)}/{len(memos)}")

    # Save final embeddings file
    save_json(EMBEDDINGS_FILE, embeddings)

    logger.info("=" * 50)
    logger.info("DONE!")
    logger.info(f"Output: {EMBEDDINGS_FILE}")
    logger.info(f"Total embeddings: {len(embeddings)}")


if __name__ == "__main__":
    main()
