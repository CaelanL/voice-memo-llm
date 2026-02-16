#!/usr/bin/env python3
"""
Extract structured metadata from voice memos.

Usage:
    python extract_metadata.py --test 5          # Test on 5 memos
    python extract_metadata.py --test-ids msg_0000,msg_0001  # Test specific memos
    python extract_metadata.py                   # Full run (auto-resumes)
"""

import argparse
import json
import logging
import os
from datetime import datetime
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
DATA_FILE = PROJECT_DIR / "voice_memo_data.json"
OUTPUT_DIR = PROJECT_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "enriched_memos.json"
PROGRESS_FILE = OUTPUT_DIR / "metadata_progress.json"
ERRORS_FILE = OUTPUT_DIR / "metadata_errors.log"
PROMPT_FILE = SCRIPT_DIR / "prompts" / "metadata_extraction_prompt.txt"


def load_prompt() -> str:
    """Load system instructions from prompt file."""
    with open(PROMPT_FILE, 'r') as f:
        return f.read()


def load_memos(filepath: Path) -> list[dict]:
    """Load memos from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def load_progress(progress_file: Path) -> dict:
    """Load progress: processed IDs and enriched data."""
    if progress_file.exists():
        with open(progress_file, 'r') as f:
            return json.load(f)
    return {"processed": [], "enriched": {}}


def save_progress(progress: dict, progress_file: Path):
    """Save progress to file."""
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    progress["last_updated"] = datetime.now().isoformat()
    progress["count"] = len(progress["processed"])
    with open(progress_file, 'w') as f:
        json.dump(progress, f, indent=2)


def log_error(memo_id: str, error: str, errors_file: Path):
    """Log error for manual review."""
    errors_file.parent.mkdir(parents=True, exist_ok=True)
    with open(errors_file, 'a') as f:
        f.write(f"{datetime.now().isoformat()} | {memo_id} | {error}\n")


def extract_metadata(client: OpenAI, memo_text: str, speaker: str, system_instructions: str) -> dict:
    """Call GPT to extract metadata from a memo."""
    input_prompt = f"""Speaker: {speaker}

<memo>
{memo_text}
</memo>

Extract the metadata from this memo."""

    response = client.responses.create(
        model="gpt-5.2",
        reasoning={"effort": "medium"},
        instructions=system_instructions,
        input=input_prompt
    )

    return response.output_text


def parse_response(response_text: str) -> dict:
    """Parse JSON response from LLM."""
    text = response_text.strip()

    # Handle potential markdown code blocks
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]

    text = text.strip()
    metadata = json.loads(text)

    # Validate required fields
    required = ["summary", "topics", "emotions", "people_mentioned", "importance_score", "questions_asked"]
    for field in required:
        if field not in metadata:
            raise ValueError(f"Missing required field: {field}")

    return metadata


def process_memo(client: OpenAI, memo: dict, system_instructions: str) -> tuple[bool, dict]:
    """
    Process a single memo and extract metadata.

    Returns: (success: bool, metadata: dict)
    """
    memo_id = memo["id"]
    memo_text = memo["text"]
    speaker = memo.get("speaker", "Unknown")

    try:
        response_text = extract_metadata(client, memo_text, speaker, system_instructions)
        metadata = parse_response(response_text)
        logger.info(f"Processed {memo_id}: topics={metadata['topics']}, importance={metadata['importance_score']}")
        return True, metadata

    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error for {memo_id}: {e}")
        log_error(memo_id, f"JSON parse error: {e}", ERRORS_FILE)
        return False, {}

    except Exception as e:
        logger.error(f"Error processing {memo_id}: {e}")
        log_error(memo_id, str(e), ERRORS_FILE)
        return False, {}


def save_enriched_memos(memos: list[dict], enriched: dict, output_file: Path):
    """Save memos with metadata to output file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Remove old LLM-extracted fields, keep everything else (word_count, date, time_of_day, day_of_week)
    REMOVE_FIELDS = {"emotion", "topics"}

    enriched_memos = []
    for memo in memos:
        memo_clean = {k: v for k, v in memo.items() if k not in REMOVE_FIELDS}
        if memo["id"] in enriched:
            memo_clean["metadata"] = enriched[memo["id"]]
        enriched_memos.append(memo_clean)

    with open(output_file, 'w') as f:
        json.dump(enriched_memos, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Extract metadata from voice memos")
    parser.add_argument("--test", type=int, help="Test mode: process only N memos")
    parser.add_argument("--test-ids", type=str, help="Test specific memo IDs (comma-separated)")
    parser.add_argument("--reset", action="store_true", help="Reset progress and start fresh")
    args = parser.parse_args()

    # Initialize OpenAI client
    client = OpenAI()

    # Load prompt
    system_instructions = load_prompt()
    logger.info(f"Loaded prompt from {PROMPT_FILE}")

    # Load memos
    logger.info(f"Loading memos from {DATA_FILE}")
    all_memos = load_memos(DATA_FILE)
    logger.info(f"Found {len(all_memos)} total memos")

    # Handle test mode with specific IDs
    memos = all_memos
    if args.test_ids:
        test_ids = set(args.test_ids.split(","))
        memos = [m for m in all_memos if m["id"] in test_ids]
        logger.info(f"Test mode: processing {len(memos)} specific memos")
    elif args.test:
        memos = all_memos[:args.test]
        logger.info(f"Test mode: processing first {len(memos)} memos")

    # Load or reset progress
    if args.reset:
        progress = {"processed": [], "enriched": {}}
        if PROGRESS_FILE.exists():
            PROGRESS_FILE.unlink()
        if OUTPUT_FILE.exists():
            OUTPUT_FILE.unlink()
        logger.info("Progress reset")
    else:
        progress = load_progress(PROGRESS_FILE)
        logger.info(f"Resuming: {len(progress['processed'])} memos already processed")

    processed_ids = set(progress["processed"])
    enriched = progress["enriched"]

    # Filter out already processed
    memos_to_process = [m for m in memos if m["id"] not in processed_ids]
    logger.info(f"Memos to process: {len(memos_to_process)}")

    if not memos_to_process:
        logger.info("No memos to process. Done!")
        return

    # Process memos
    success_count = 0
    error_count = 0

    for i, memo in enumerate(memos_to_process):
        logger.info(f"Processing {i+1}/{len(memos_to_process)}: {memo['id']}")

        success, metadata = process_memo(client, memo, system_instructions)

        if success:
            success_count += 1
            processed_ids.add(memo["id"])
            enriched[memo["id"]] = metadata
            progress["processed"] = list(processed_ids)
            progress["enriched"] = enriched
            save_progress(progress, PROGRESS_FILE)
        else:
            error_count += 1

    # Save final enriched memos
    save_enriched_memos(all_memos, enriched, OUTPUT_FILE)

    # Summary
    logger.info("=" * 50)
    logger.info("DONE!")
    logger.info(f"Processed: {success_count} memos")
    logger.info(f"Errors: {error_count} memos")
    logger.info(f"Total enriched: {len(enriched)} memos")
    logger.info(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
