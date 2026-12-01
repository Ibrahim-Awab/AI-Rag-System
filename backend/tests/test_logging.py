import json
import logging

from app.core.logging import JsonFormatter, RequestIdFilter, request_id_var


def format_record(**extra) -> dict:
    record = logging.LogRecord("app.test", logging.INFO, __file__, 1, "document_processed", None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    RequestIdFilter().filter(record)
    return json.loads(JsonFormatter().format(record))


def test_json_log_contains_event_and_extra_fields():
    line = format_record(document_id="abc", chunks=38)
    assert line["event"] == "document_processed"
    assert line["level"] == "INFO"
    assert line["document_id"] == "abc"
    assert line["chunks"] == 38
    assert line["ts"].endswith("Z")


def test_request_id_from_context_is_included():
    token = request_id_var.set("req-123")
    try:
        assert format_record()["request_id"] == "req-123"
    finally:
        request_id_var.reset(token)


def test_no_reserved_logrecord_names_used_in_extra():
    """`extra={"filename": ...}` raises KeyError at log time — keep the codebase free of it."""
    import re
    from pathlib import Path

    reserved = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}
    for path in Path("app").rglob("*.py"):
        for match in re.finditer(r"extra=\{([^}]*)\}", path.read_text()):
            keys = set(re.findall(r'"(\w+)":', match.group(1)))
            assert not keys & reserved, f"{path}: reserved key(s) {keys & reserved} in logging extra"


def test_non_json_values_do_not_crash_logging(tmp_path):
    assert format_record(path=tmp_path)["path"] == str(tmp_path)
