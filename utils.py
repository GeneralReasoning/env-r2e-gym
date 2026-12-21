import re


def parse_log(log: str | None) -> dict[str, str]:
    """Parse pytest's short test summary into the dataset's test-name mapping.

    Only a leading status token determines the outcome: failure messages can
    themselves contain words such as PASSED. Preserve the legacy test-name
    format (the path is omitted) used by expected_output_json.
    """
    if log is None or "short test summary info" not in log:
        return {}
    summary = log.split("short test summary info", 1)[1]
    results = {}
    # A pass followed by a teardown error must not be scored as a pass.
    priority = {"PASSED": 0, "FAILED": 1, "ERROR": 2}
    for line in summary.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        match = re.match(r"^(PASSED|FAILED|ERROR)\s+(.+)$", line)
        if not match:
            continue
        status, nodeid = match.groups()
        nodeid = nodeid.split(" - ", 1)[0]
        name = ".".join(nodeid.split("::")[1:])
        if not name:
            continue
        if name not in results or priority[status] > priority[results[name]]:
            results[name] = status
    return results


# Function to remove ANSI escape codes
def decolor_dict_keys(dict_to_decolor: dict[str, str]) -> dict[str, str]:
    decolor = lambda key: re.sub(r"\u001b\[\d+m", "", key)
    return {decolor(k): v for k, v in dict_to_decolor.items()}


def decode_patch_bytes(patch_bytes: bytes) -> str:
    """Decode patch bytes robustly.

    Prefers UTF-8, then uses UTF-8 with surrogateescape to losslessly preserve
    any non-UTF-8 bytes. Falls back to latin-1, and finally replaces invalid
    sequences to ensure we never raise.
    """
    try:
        return patch_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # Lossless round-trip for arbitrary bytes when re-encoding with utf-8
        # using the same error handler.
        try:
            return patch_bytes.decode("utf-8", errors="surrogateescape")
        except Exception:
            try:
                return patch_bytes.decode("latin-1")
            except Exception:
                return patch_bytes.decode("utf-8", errors="replace")
