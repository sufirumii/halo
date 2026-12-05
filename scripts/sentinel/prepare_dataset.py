#!/usr/bin/env python3
"""Build, deduplicate, and stratified-split the mixed tool-recovery SFT dataset."""

import argparse
import hashlib
import json
import logging
import os
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def normalize_recovery_row(row: dict[str, Any]) -> dict[str, str]:
    """Normalize an agentic-tool-recovery-sft row."""
    return {
        "messages": json.dumps(row["messages"], ensure_ascii=False),
        "tools": json.dumps(row["tools"], ensure_ascii=False),
        "source": "agentic-tool-recovery",
        "pattern": row["metadata"]["pattern"],
    }


def normalize_apigen_row(row: dict[str, Any]) -> dict[str, str] | None:
    """Convert a ShareGPT-formatted Salesforce/APIGen-MT-5k row to OpenAI messages + tools."""
    try:
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        if not isinstance(tools, list):
            return None

        messages: list[dict[str, Any]] = []
        if row.get("system"):
            messages.append({"role": "system", "content": row["system"]})

        call_idx = 0
        last_call_id = "call_0"
        last_tool_name = "tool"

        for turn in row["conversations"]:
            role = turn["from"]
            val = turn["value"]
            if role == "human":
                messages.append({"role": "user", "content": val})
            elif role == "gpt":
                messages.append({"role": "assistant", "content": val})
            elif role == "function_call":
                fc = json.loads(val) if isinstance(val, str) else val
                name = fc.get("name", "tool")
                args = fc.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    return None
                last_call_id = f"call_{call_idx}"
                last_tool_name = name
                call_idx += 1
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": last_call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": args},
                            }
                        ],
                    }
                )
            elif role == "observation":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": last_call_id,
                        "name": last_tool_name,
                        "content": val if isinstance(val, str) else json.dumps(val),
                    }
                )
            else:
                return None

        return {
            "messages": json.dumps(messages, ensure_ascii=False),
            "tools": json.dumps(tools, ensure_ascii=False),
            "source": "apigen-mt-5k",
            "pattern": "apigen_mt",
        }
    except Exception:
        return None


def deduplicate_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Remove duplicate trajectories using SHA-256 of the first two messages."""
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        msgs = json.loads(row["messages"])
        key = json.dumps(msgs[:2], sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(row)
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare mixed tool-recovery dataset.")
    parser.add_argument("--target_repo", default="Rumiii/agentic-tool-recovery-mix")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--public", action="store_true", help="Push dataset as public")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")

    logger.info("Loading CompassioninMachineLearning/agentic-tool-recovery-sft...")
    rec_ds = load_dataset("CompassioninMachineLearning/agentic-tool-recovery-sft", split="train", token=token)
    rec_rows = [normalize_recovery_row(r) for r in rec_ds]

    logger.info("Loading Salesforce/APIGen-MT-5k...")
    api_ds = load_dataset("Salesforce/APIGen-MT-5k", split="train", token=token)
    api_rows = [r for r in (normalize_apigen_row(x) for x in api_ds) if r is not None]
    logger.info("Loaded %d recovery rows and %d valid APIGen-MT rows.", len(rec_rows), len(api_rows))

    deduped = deduplicate_rows(rec_rows + api_rows)
    logger.info("Unique rows after deduplication: %d", len(deduped))

    full_ds = Dataset.from_list(deduped).class_encode_column("pattern")
    split_ds = full_ds.train_test_split(test_size=args.test_size, seed=args.seed, stratify_by_column="pattern")
    ds_dict = DatasetDict({"train": split_ds["train"], "test": split_ds["test"]})

    ds_dict.push_to_hub(args.target_repo, private=not args.public, token=token)
    logger.info("Pushed train=%d, test=%d to %s", len(ds_dict["train"]), len(ds_dict["test"]), args.target_repo)


if __name__ == "__main__":
    main()
