import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/sentinel"))
from prepare_dataset import deduplicate_rows, normalize_apigen_row, normalize_recovery_row


def test_normalize_recovery_row():
    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "search"}}],
        "metadata": {"pattern": "broad_to_city"},
    }
    out = normalize_recovery_row(row)
    assert out["source"] == "agentic-tool-recovery"
    assert out["pattern"] == "broad_to_city"
    assert json.loads(out["messages"]) == row["messages"]


def test_normalize_apigen_row_valid_and_invalid():
    valid = {
        "system": "sys",
        "tools": json.dumps([{"type": "function", "function": {"name": "get_weather"}}]),
        "conversations": [
            {"from": "human", "value": "weather?"},
            {"from": "function_call", "value": json.dumps({"name": "get_weather", "arguments": {"city": "Paris"}})},
            {"from": "observation", "value": "20C"},
            {"from": "gpt", "value": "It is 20C."},
        ],
    }
    out = normalize_apigen_row(valid)
    assert out is not None
    msgs = json.loads(out["messages"])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}

    invalid = {"tools": "not-json", "conversations": []}
    assert normalize_apigen_row(invalid) is None


def test_deduplicate_rows():
    r1 = {"messages": json.dumps([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]), "tools": "[]", "source": "a", "pattern": "p"}
    r2 = {"messages": json.dumps([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "diff"}]), "tools": "[]", "source": "a", "pattern": "p"}
    r3 = {"messages": json.dumps([{"role": "system", "content": "s"}, {"role": "user", "content": "u2"}]), "tools": "[]", "source": "a", "pattern": "p"}
    assert len(deduplicate_rows([r1, r2, r3])) == 2
