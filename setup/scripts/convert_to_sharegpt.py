#!/usr/bin/env python3
"""Convert training data from messages format to ShareGPT format."""

import json
from pathlib import Path

INPUT_FILE = Path(__file__).parent.parent / "training_data" / "training_data.jsonl"
OUTPUT_FILE = Path(__file__).parent.parent / "training_data" / "training_data_sharegpt.jsonl"

def convert():
    converted = 0

    with open(INPUT_FILE, 'r') as f_in, open(OUTPUT_FILE, 'w') as f_out:
        for line in f_in:
            data = json.loads(line)
            messages = data.get("messages", [])

            conversations = []
            for msg in messages:
                role = msg.get("role")
                content = msg.get("content")

                # Skip system messages
                if role == "system":
                    continue
                # Map user -> human
                elif role == "user":
                    conversations.append({"from": "human", "value": content})
                # Map assistant -> gpt
                elif role == "assistant":
                    conversations.append({"from": "gpt", "value": content})

            if len(conversations) >= 2:  # Need at least human + gpt
                output = {"conversations": conversations}
                f_out.write(json.dumps(output) + "\n")
                converted += 1

    print(f"Converted {converted} examples")
    print(f"Output: {OUTPUT_FILE}")

if __name__ == "__main__":
    convert()
