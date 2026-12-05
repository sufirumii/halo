import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/sentinel"))
from eval_sentinel import parse_qwen35_tool_call


def test_parse_xml_tool_call():
    raw = "<tool_call><function=search_experiences><parameter=city>Honolulu</parameter><parameter=num_tickets>2</parameter></function></tool_call>"
    parsed = parse_qwen35_tool_call(raw)
    assert parsed == {"name": "search_experiences", "arguments": {"city": "Honolulu", "num_tickets": 2}}


def test_parse_json_tool_call():
    raw = '<tool_call>{"name": "check_availability", "arguments": {"id": "abc"}}</tool_call>'
    parsed = parse_qwen35_tool_call(raw)
    assert parsed == {"name": "check_availability", "arguments": {"id": "abc"}}


def test_parse_no_tool_call():
    assert parse_qwen35_tool_call("All set! Booked your tickets.") is None
