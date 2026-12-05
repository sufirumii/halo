#!/usr/bin/env python3
"""Evaluate Base vs. Sentinel tool-calling and error-recovery accuracy across 3 seeds."""

import argparse
import json
import logging
import os
import random
import re
import time
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_qwen35_tool_call(text: str) -> dict[str, Any] | None:
    """Parse Qwen3.5 XML (<function=name><parameter=k>v</parameter></function>) or JSON tool calls."""
    fn_match = re.search(r"<function=([^>\s]+)>([\s\S]*?)</function>", text)
    if fn_match:
        name = fn_match.group(1).strip()
        body = fn_match.group(2)
        args: dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>([\s\S]*?)</parameter>", body):
            k = pm.group(1).strip()
            v_raw = pm.group(2).strip()
            try:
                args[k] = json.loads(v_raw)
            except Exception:
                args[k] = v_raw
        return {"name": name, "arguments": args}

    tc_match = re.search(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", text)
    if tc_match:
        try:
            obj = json.loads(tc_match.group(1))
            args = obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            return {"name": obj.get("name", ""), "arguments": args}
        except Exception:
            return None
    return None


def extract_eval_cases(dataset: Any, max_per_source: int = 100, seed: int = 42) -> list[dict[str, Any]]:
    """Select stratified evaluation turns (post-error recovery turn when present)."""
    rng = random.Random(seed)
    by_source: dict[str, list[dict[str, Any]]] = {"agentic-tool-recovery": [], "apigen-mt-5k": []}

    for row in dataset:
        msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        target_idx = None
        for i, m in enumerate(msgs):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                if i > 0 and msgs[i - 1].get("role") == "tool" and (
                    "No experiences found" in str(msgs[i - 1].get("content", ""))
                    or "error" in str(msgs[i - 1].get("content", "")).lower()
                ):
                    target_idx = i
                    break
                if target_idx is None:
                    target_idx = i
        if target_idx is not None:
            gt_call = msgs[target_idx]["tool_calls"][0]["function"]
            gt_args = gt_call["arguments"]
            if isinstance(gt_args, str):
                gt_args = json.loads(gt_args)
            by_source.setdefault(row["source"], []).append(
                {
                    "prefix": msgs[:target_idx],
                    "tools": tools,
                    "gt_name": gt_call["name"],
                    "gt_args": gt_args,
                    "source": row["source"],
                    "pattern": row["pattern"],
                }
            )

    selected: list[dict[str, Any]] = []
    for items in by_source.values():
        rng.shuffle(items)
        selected.extend(items[:max_per_source])
    return selected


def evaluate_model(model_id: str, cases: list[dict[str, Any]], seed: int, token: str | None) -> dict[str, Any]:
    """Run BF16 evaluation on one model and seed."""
    logger.info("Loading %s (seed=%d)...", model_id, seed)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=token,
    )
    model.eval()
    logger.info("Loaded in %.1fs", time.time() - t0)

    torch.manual_seed(seed)
    stats = {
        "overall": {"n": 0, "name_ok": 0, "exact_ok": 0},
        "agentic-tool-recovery": {"n": 0, "name_ok": 0, "exact_ok": 0},
        "apigen-mt-5k": {"n": 0, "name_ok": 0, "exact_ok": 0},
    }

    for idx, case in enumerate(cases):
        prompt = tokenizer.apply_chat_template(
            case["prefix"],
            tools=case["tools"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=False)
        pred = parse_qwen35_tool_call(gen)

        name_ok = pred is not None and pred["name"] == case["gt_name"]
        exact_ok = name_ok and pred["arguments"] == case["gt_args"]

        for key in ("overall", case["source"]):
            stats[key]["n"] += 1
            stats[key]["name_ok"] += int(name_ok)
            stats[key]["exact_ok"] += int(exact_ok)

        if (idx + 1) % 50 == 0:
            o = stats["overall"]
            logger.info("[%d/%d] name_acc=%.3f exact_acc=%.3f", idx + 1, len(cases), o["name_ok"] / o["n"], o["exact_ok"] / o["n"])

    del model
    torch.cuda.empty_cache()

    return {
        k: {
            "n": v["n"],
            "name_acc": round(v["name_ok"] / max(v["n"], 1), 4),
            "exact_acc": round(v["exact_ok"] / max(v["n"], 1), 4),
        }
        for k, v in stats.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3-seed tool-recovery benchmark for Qwen3.5-35B-A3B-Sentinel.")
    parser.add_argument("--base_model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--tuned_model", default="Rumiii/Qwen3.5-35B-A3B-Sentinel")
    parser.add_argument("--eval_dataset", default="Rumiii/agentic-tool-recovery-mix")
    parser.add_argument("--max_per_source", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--out_json", default="/tmp/eval_results.json")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    ds = load_dataset(args.eval_dataset, split="test", token=token)

    results: dict[str, dict[str, Any]] = {"base": {}, "sentinel": {}}
    for seed in args.seeds:
        cases = extract_eval_cases(ds, max_per_source=args.max_per_source, seed=seed)
        results["base"][str(seed)] = evaluate_model(args.base_model, cases, seed, token)
        results["sentinel"][str(seed)] = evaluate_model(args.tuned_model, cases, seed, token)

    def mean_metric(model_key: str, split_key: str, metric: str) -> float:
        vals = [results[model_key][str(s)][split_key][metric] for s in args.seeds]
        return round(sum(vals) / len(vals), 4)

    summary = {}
    for split_key in ("overall", "agentic-tool-recovery", "apigen-mt-5k"):
        b_exact = mean_metric("base", split_key, "exact_acc")
        s_exact = mean_metric("sentinel", split_key, "exact_acc")
        summary[split_key] = {
            "base_name_acc": mean_metric("base", split_key, "name_acc"),
            "sentinel_name_acc": mean_metric("sentinel", split_key, "name_acc"),
            "base_exact_acc": b_exact,
            "sentinel_exact_acc": s_exact,
            "exact_delta": round(s_exact - b_exact, 4),
        }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"seeds": args.seeds, "summary": summary, "per_seed": results}, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
