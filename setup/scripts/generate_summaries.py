#!/usr/bin/env python3
"""
Generate Level 2 hierarchical summaries from Level 1 memo summaries.

Pass 1: Monthly summaries (per speaker)
Pass 2: Topic summaries (per speaker)

Usage:
    python generate_summaries.py                    # Full run (auto-resumes)
    python generate_summaries.py --monthly-only     # Only monthly summaries
    python generate_summaries.py --topics-only      # Only topic summaries
    python generate_summaries.py --test-month 2023-09  # Test on one month
    python generate_summaries.py --reset            # Start fresh
"""

import argparse
import json
import logging
from collections import defaultdict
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
DATA_DIR = PROJECT_DIR / "data"
ENRICHED_MEMOS_FILE = DATA_DIR / "enriched_memos.json"
SUMMARIES_DIR = DATA_DIR / "summaries"
MONTHLY_FILE = SUMMARIES_DIR / "monthly.json"
TOPICS_FILE = SUMMARIES_DIR / "topics.json"
PROGRESS_FILE = SUMMARIES_DIR / "progress.json"
PROMPTS_DIR = SCRIPT_DIR / "prompts"
MONTHLY_PROMPT_FILE = PROMPTS_DIR / "monthly_summary_prompt.txt"
TOPIC_PROMPT_FILE = PROMPTS_DIR / "topic_summary_prompt.txt"

SPEAKERS = ["Austin", "Caelan"]


def load_json(filepath: Path):
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(filepath: Path, data):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        return load_json(PROGRESS_FILE)
    return {"monthly": [], "topics": []}


def save_progress(progress: dict):
    progress["last_updated"] = datetime.now().isoformat()
    save_json(PROGRESS_FILE, progress)


def load_prompt(filepath: Path) -> str:
    with open(filepath, 'r') as f:
        return f.read()


def group_by_monthly(memos: list[dict]) -> dict:
    """Group memos by (month, speaker)."""
    groups = defaultdict(lambda: {"Austin": [], "Caelan": []})
    for memo in memos:
        month = memo["date"][:7]  # YYYY-MM
        speaker = memo["speaker"]
        groups[month][speaker].append(memo)
    return dict(groups)


def group_by_topic(memos: list[dict]) -> dict:
    """Group memos by (topic, speaker)."""
    groups = defaultdict(lambda: {"Austin": [], "Caelan": []})
    for memo in memos:
        speaker = memo["speaker"]
        for topic in memo["metadata"]["topics"]:
            groups[topic][speaker].append(memo)
    return dict(groups)


def build_monthly_input(memos: list[dict], speaker: str, month: str) -> str:
    """Build input for monthly summary prompt."""
    summaries = [m["metadata"]["summary"] for m in memos]
    numbered = [f"{i+1}. {s}" for i, s in enumerate(summaries)]
    return "\n".join(numbered)


def build_topic_input(memos: list[dict], speaker: str, topic: str) -> str:
    """Build input for topic summary prompt."""
    # Sort by date for chronological view
    sorted_memos = sorted(memos, key=lambda m: m["date"])
    summaries = [f"[{m['date']}] {m['metadata']['summary']}" for m in sorted_memos]
    return "\n".join(summaries)


def call_llm(client: OpenAI, system_prompt: str, user_input: str) -> str:
    """Call GPT to generate summary."""
    response = client.responses.create(
        model="gpt-5.2",
        reasoning={"effort": "medium"},
        instructions=system_prompt,
        input=user_input
    )
    return response.output_text.strip()


def generate_monthly_summaries(
    client: OpenAI,
    memos: list[dict],
    progress: dict,
    monthly_prompt: str,
    filter_month: str = None
) -> dict:
    """Generate all monthly summaries."""

    # Load existing or start fresh
    if MONTHLY_FILE.exists():
        monthly_data = load_json(MONTHLY_FILE)
    else:
        monthly_data = {}

    groups = group_by_monthly(memos)
    completed = set(progress.get("monthly", []))

    months_to_process = [filter_month] if filter_month else sorted(groups.keys())

    for month in months_to_process:
        if month not in groups:
            logger.warning(f"Month {month} not found in data")
            continue
        for speaker in SPEAKERS:
            key = f"{month}_{speaker}"

            if key in completed:
                logger.info(f"Skipping {key} (already done)")
                continue

            speaker_memos = groups[month][speaker]

            if not speaker_memos:
                logger.info(f"Skipping {key} (no memos)")
                continue

            logger.info(f"Generating monthly summary: {key} ({len(speaker_memos)} memos)")

            # Build input
            summaries_text = build_monthly_input(speaker_memos, speaker, month)
            user_input = f"Speaker: {speaker}\nMonth: {month}\nMemo count: {len(speaker_memos)}\n\n{summaries_text}"

            # Call LLM
            summary = call_llm(client, monthly_prompt, user_input)

            # Store result
            if month not in monthly_data:
                monthly_data[month] = {}
            monthly_data[month][speaker] = {
                "summary": summary,
                "memo_count": len(speaker_memos)
            }

            # Save progress
            save_json(MONTHLY_FILE, monthly_data)
            progress["monthly"].append(key)
            save_progress(progress)

            logger.info(f"Completed {key}")

    return monthly_data


def generate_topic_summaries(
    client: OpenAI,
    memos: list[dict],
    progress: dict,
    topic_prompt: str
) -> dict:
    """Generate all topic summaries."""

    # Load existing or start fresh
    if TOPICS_FILE.exists():
        topics_data = load_json(TOPICS_FILE)
    else:
        topics_data = {}

    groups = group_by_topic(memos)
    completed = set(progress.get("topics", []))

    for topic in sorted(groups.keys()):
        for speaker in SPEAKERS:
            key = f"{topic}_{speaker}"

            if key in completed:
                logger.info(f"Skipping {key} (already done)")
                continue

            speaker_memos = groups[topic][speaker]

            if not speaker_memos:
                logger.info(f"Skipping {key} (no memos)")
                continue

            logger.info(f"Generating topic summary: {key} ({len(speaker_memos)} memos)")

            # Build input
            summaries_text = build_topic_input(speaker_memos, speaker, topic)
            user_input = f"Speaker: {speaker}\nTopic: {topic}\nMemo count: {len(speaker_memos)}\n\n{summaries_text}"

            # Call LLM
            summary = call_llm(client, topic_prompt, user_input)

            # Store result
            if topic not in topics_data:
                topics_data[topic] = {}
            topics_data[topic][speaker] = {
                "summary": summary,
                "memo_count": len(speaker_memos)
            }

            # Save progress
            save_json(TOPICS_FILE, topics_data)
            progress["topics"].append(key)
            save_progress(progress)

            logger.info(f"Completed {key}")

    return topics_data


def main():
    parser = argparse.ArgumentParser(description="Generate Level 2 summaries")
    parser.add_argument("--monthly-only", action="store_true", help="Only generate monthly summaries")
    parser.add_argument("--topics-only", action="store_true", help="Only generate topic summaries")
    parser.add_argument("--test-month", type=str, help="Test on one month (e.g., 2023-09)")
    parser.add_argument("--reset", action="store_true", help="Reset progress and start fresh")
    args = parser.parse_args()

    # Initialize
    client = OpenAI()
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

    # Determine what to run
    run_monthly = not args.topics_only
    run_topics = not args.monthly_only and not args.test_month  # Skip topics in test mode

    # Load memos
    logger.info(f"Loading memos from {ENRICHED_MEMOS_FILE}")
    memos = load_json(ENRICHED_MEMOS_FILE)
    logger.info(f"Loaded {len(memos)} memos")

    # Load prompts (only load what we need)
    monthly_prompt = load_prompt(MONTHLY_PROMPT_FILE) if run_monthly else None
    topic_prompt = load_prompt(TOPIC_PROMPT_FILE) if run_topics else None
    logger.info("Loaded prompts")

    # Handle reset
    if args.reset:
        progress = {"monthly": [], "topics": []}
        if MONTHLY_FILE.exists():
            MONTHLY_FILE.unlink()
        if TOPICS_FILE.exists():
            TOPICS_FILE.unlink()
        if PROGRESS_FILE.exists():
            PROGRESS_FILE.unlink()
        logger.info("Progress reset")
    else:
        progress = load_progress()
        logger.info(f"Resuming: {len(progress.get('monthly', []))} monthly, {len(progress.get('topics', []))} topics done")

    if run_monthly:
        logger.info("=" * 50)
        logger.info("PASS 1: Monthly Summaries")
        logger.info("=" * 50)
        generate_monthly_summaries(client, memos, progress, monthly_prompt, filter_month=args.test_month)

    if run_topics:
        logger.info("=" * 50)
        logger.info("PASS 2: Topic Summaries")
        logger.info("=" * 50)
        generate_topic_summaries(client, memos, progress, topic_prompt)

    # Summary
    logger.info("=" * 50)
    logger.info("DONE!")
    logger.info(f"Monthly summaries: {MONTHLY_FILE}")
    logger.info(f"Topic summaries: {TOPICS_FILE}")


if __name__ == "__main__":
    main()
