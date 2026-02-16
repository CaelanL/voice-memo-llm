#!/usr/bin/env python3
"""
Generate fine-tuning training data from voice memos.

Usage:
    python generate_training_data.py --test 5          # Test on 5 memos
    python generate_training_data.py --test-ids msg_0000,msg_0001  # Test specific memos
    python generate_training_data.py                   # Full run (auto-resumes)
"""

import argparse
import json
import logging
import os
import sys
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
OUTPUT_DIR = PROJECT_DIR / "training_data"
TRAINING_DATA_FILE = OUTPUT_DIR / "training_data.jsonl"
PROGRESS_FILE = OUTPUT_DIR / "progress.json"
ERRORS_FILE = OUTPUT_DIR / "errors.log"
USAGE_FILE = OUTPUT_DIR / "usage.jsonl"
PROMPT_FILE = SCRIPT_DIR / "prompts" / "training_data_prompt.txt"

# Pricing per 1M tokens (GPT-5.2)
INPUT_COST_PER_M = 1.75
OUTPUT_COST_PER_M = 14.00


def load_prompt() -> str:
    """Load system instructions from prompt file."""
    with open(PROMPT_FILE, 'r') as f:
        return f.read()


def load_memos(filepath: Path) -> list[dict]:
    """Load memos from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def filter_by_speaker(memos: list[dict], speaker: str = "Austin") -> list[dict]:
    """Filter memos by speaker."""
    return [m for m in memos if m.get("speaker") == speaker]


def load_progress(progress_file: Path) -> set:
    """Load set of already processed memo IDs."""
    if progress_file.exists():
        with open(progress_file, 'r') as f:
            data = json.load(f)
            return set(data.get("processed", []))
    return set()


def save_progress(processed_ids: set, progress_file: Path):
    """Save progress to file."""
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    with open(progress_file, 'w') as f:
        json.dump({
            "processed": list(processed_ids),
            "last_updated": datetime.now().isoformat(),
            "count": len(processed_ids)
        }, f, indent=2)


def log_error(memo_id: str, error: str, errors_file: Path):
    """Log error for manual review."""
    errors_file.parent.mkdir(parents=True, exist_ok=True)
    with open(errors_file, 'a') as f:
        f.write(f"{datetime.now().isoformat()} | {memo_id} | {error}\n")


def generate_training_pairs(client: OpenAI, memo_text: str, system_instructions: str):
    """Call GPT-5.2 to generate training pairs from a memo.

    Returns: (output_text, usage_dict)
    """
    input_prompt = f"""<memo>
{memo_text}
</memo>

Generate 2-4 training pairs from this memo. Each pair has an instruction (a prompt that would naturally elicit this response) and a response (Austin's words)."""

    response = client.responses.create(
        model="gpt-5.2",
        reasoning={"effort": "medium"},
        instructions=system_instructions,
        input=input_prompt
    )

    # Extract usage info
    usage = {}
    if hasattr(response, 'usage') and response.usage:
        u = response.usage
        usage = {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "reasoning_tokens": u.output_tokens_details.reasoning_tokens if u.output_tokens_details else 0,
            "total_tokens": u.total_tokens,
        }
        # Calculate cost
        usage["cost_usd"] = round(
            (usage["input_tokens"] / 1_000_000 * INPUT_COST_PER_M) +
            (usage["output_tokens"] / 1_000_000 * OUTPUT_COST_PER_M),
            6
        )

    return response.output_text, usage


def parse_response(response_text: str) -> list[dict]:
    """Parse JSON response from LLM."""
    # Try to extract JSON from response
    text = response_text.strip()

    # Handle potential markdown code blocks
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]

    text = text.strip()

    # Parse JSON
    pairs = json.loads(text)

    # Validate structure
    if not isinstance(pairs, list):
        raise ValueError("Response is not a JSON array")

    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("Array element is not an object")
        if "messages" not in pair:
            raise ValueError("Pair missing 'messages' field")
        if not isinstance(pair["messages"], list) or len(pair["messages"]) != 3:
            raise ValueError("'messages' must be an array of 3 elements (system, user, assistant)")

    return pairs


def append_training_data(pairs: list[dict], output_file: Path):
    """Append training pairs to JSONL file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'a') as f:
        for pair in pairs:
            f.write(json.dumps(pair) + "\n")


def log_usage(memo_id: str, usage: dict, usage_file: Path):
    """Log token usage for a memo."""
    usage_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {"memo_id": memo_id, **usage}
    with open(usage_file, 'a') as f:
        f.write(json.dumps(entry) + "\n")


def process_memo(client: OpenAI, memo: dict, output_file: Path, system_instructions: str) -> tuple[bool, int, dict]:
    """
    Process a single memo and generate training pairs.

    Returns: (success: bool, num_pairs: int, usage: dict)
    """
    memo_id = memo["id"]
    memo_text = memo["text"]

    try:
        # Generate training pairs
        response_text, usage = generate_training_pairs(client, memo_text, system_instructions)

        # Parse response
        pairs = parse_response(response_text)

        # Append to training data
        append_training_data(pairs, output_file)

        # Log usage
        if usage:
            log_usage(memo_id, usage, USAGE_FILE)
            logger.info(f"Processed {memo_id}: {len(pairs)} pairs | {usage['input_tokens']} in, {usage['output_tokens']} out, ${usage['cost_usd']:.4f}")
        else:
            logger.info(f"Processed {memo_id}: generated {len(pairs)} pairs")

        return True, len(pairs), usage

    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error for {memo_id}: {e}")
        log_error(memo_id, f"JSON parse error: {e}", ERRORS_FILE)
        return False, 0, {}

    except Exception as e:
        logger.error(f"Error processing {memo_id}: {e}")
        log_error(memo_id, str(e), ERRORS_FILE)
        return False, 0, {}


def main():
    parser = argparse.ArgumentParser(description="Generate fine-tuning training data from voice memos")
    parser.add_argument("--test", type=int, help="Test mode: process only N memos")
    parser.add_argument("--test-ids", type=str, help="Test specific memo IDs (comma-separated)")
    parser.add_argument("--speaker", type=str, default="Austin", help="Speaker to process (default: Austin)")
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
    memos = filter_by_speaker(all_memos, args.speaker)
    logger.info(f"Found {len(memos)} memos from {args.speaker}")

    # Handle test mode with specific IDs
    if args.test_ids:
        test_ids = set(args.test_ids.split(","))
        memos = [m for m in memos if m["id"] in test_ids]
        logger.info(f"Test mode: processing {len(memos)} specific memos")

    # Handle test mode with count
    elif args.test:
        memos = memos[:args.test]
        logger.info(f"Test mode: processing first {len(memos)} memos")

    # Load or reset progress
    if args.reset:
        processed_ids = set()
        # Clear output files
        if TRAINING_DATA_FILE.exists():
            TRAINING_DATA_FILE.unlink()
        if PROGRESS_FILE.exists():
            PROGRESS_FILE.unlink()
        logger.info("Progress reset")
    else:
        processed_ids = load_progress(PROGRESS_FILE)
        logger.info(f"Resuming: {len(processed_ids)} memos already processed")

    # Filter out already processed
    memos_to_process = [m for m in memos if m["id"] not in processed_ids]
    logger.info(f"Memos to process: {len(memos_to_process)}")

    if not memos_to_process:
        logger.info("No memos to process. Done!")
        return

    # Process memos
    total_pairs = 0
    success_count = 0
    error_count = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost = 0.0

    for i, memo in enumerate(memos_to_process):
        logger.info(f"Processing {i+1}/{len(memos_to_process)}: {memo['id']}")

        success, num_pairs, usage = process_memo(client, memo, TRAINING_DATA_FILE, system_instructions)

        if success:
            success_count += 1
            total_pairs += num_pairs
            processed_ids.add(memo["id"])
            save_progress(processed_ids, PROGRESS_FILE)
            if usage:
                total_input_tokens += usage.get("input_tokens", 0)
                total_output_tokens += usage.get("output_tokens", 0)
                total_cost += usage.get("cost_usd", 0)
        else:
            error_count += 1

    # Summary
    logger.info("=" * 50)
    logger.info(f"DONE!")
    logger.info(f"Processed: {success_count} memos")
    logger.info(f"Errors: {error_count} memos")
    logger.info(f"Total training pairs: {total_pairs}")
    logger.info(f"Total tokens: {total_input_tokens} in, {total_output_tokens} out")
    logger.info(f"Total cost: ${total_cost:.4f}")
    logger.info(f"Output: {TRAINING_DATA_FILE}")


if __name__ == "__main__":
    main()
