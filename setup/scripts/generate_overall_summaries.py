#!/usr/bin/env python3
"""
Generate Level 3 overall summaries from Level 2 monthly summaries.

One summary per speaker (Austin, Caelan).

Usage:
    python generate_overall_summaries.py
"""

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
SUMMARIES_DIR = DATA_DIR / "summaries"
MONTHLY_FILE = SUMMARIES_DIR / "monthly.json"
OVERALL_FILE = SUMMARIES_DIR / "overall.json"
PROMPT_FILE = SCRIPT_DIR / "prompts" / "overall_summary_prompt.txt"

SPEAKERS = ["Austin", "Caelan"]


def load_json(filepath: Path):
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(filepath: Path, data):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_prompt(filepath: Path) -> str:
    with open(filepath, 'r') as f:
        return f.read()


def build_input(monthly_data: dict, speaker: str) -> str:
    """Build chronological list of monthly summaries for a speaker."""
    lines = []
    for month in sorted(monthly_data.keys()):
        if speaker in monthly_data[month]:
            summary = monthly_data[month][speaker]["summary"]
            lines.append(f"[{month}] {summary}")
    return "\n\n".join(lines)


def call_llm(client: OpenAI, system_prompt: str, user_input: str) -> str:
    """Call GPT to generate summary."""
    response = client.responses.create(
        model="gpt-5.2",
        reasoning={"effort": "medium"},
        instructions=system_prompt,
        input=user_input
    )
    return response.output_text.strip()


def main():
    client = OpenAI()

    # Load data
    logger.info(f"Loading monthly summaries from {MONTHLY_FILE}")
    monthly_data = load_json(MONTHLY_FILE)
    logger.info(f"Found {len(monthly_data)} months")

    # Load prompt
    system_prompt = load_prompt(PROMPT_FILE)
    logger.info("Loaded prompt")

    # Generate overall summaries
    overall_data = {}

    for speaker in SPEAKERS:
        logger.info(f"Generating overall summary for {speaker}...")

        # Build input
        summaries_text = build_input(monthly_data, speaker)
        month_count = sum(1 for m in monthly_data.values() if speaker in m)
        user_input = f"Speaker: {speaker}\nMonthly summaries ({month_count} months):\n\n{summaries_text}"

        # Call LLM
        summary = call_llm(client, system_prompt, user_input)

        overall_data[speaker] = {
            "summary": summary,
            "monthly_count": month_count
        }

        logger.info(f"Completed {speaker}")

    # Save
    save_json(OVERALL_FILE, overall_data)

    logger.info("=" * 50)
    logger.info("DONE!")
    logger.info(f"Output: {OVERALL_FILE}")


if __name__ == "__main__":
    main()
