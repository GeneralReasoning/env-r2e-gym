"""Regression tests for grading pytest's short summary."""
import os
import subprocess
import sys

import pytest

from utils import parse_log


def test_rejects_status_in_failure_message():
    log = ("=== short test summary info ===\n"
           "PASSED r2e_tests/test_1.py::TestX::test_ok\n"
           "FAILED r2e_tests/test_1.py::TestX::test_fix - AssertionError: PASSED\n"
           "ERROR r2e_tests/test_1.py::TestX::test_setup - PASSED\n")
    assert parse_log(log) == {
        "TestX.test_ok": "PASSED", "TestX.test_fix": "FAILED",
        "TestX.test_setup": "ERROR",
    }


def test_color_parametrization_and_teardown_error():
    log = ("=== short test summary info ===\n"
           "\x1b[32mPASSED\x1b[0m test_x.py::test_param[FAILED value]\n"
           "PASSED test_x.py::test_teardown\n"
           "\x1b[31mERROR\x1b[0m test_x.py::test_teardown - PASSED\n")
    assert parse_log(log) == {"test_param[FAILED value]": "PASSED", "test_teardown": "ERROR"}


def test_ignores_non_summary_and_unrecognized_lines():
    assert parse_log(None) == {}
    assert parse_log("PASSED test_a.py::test_a") == {}
    assert parse_log("short test summary info\nnoise PASSED test_a.py::test_a\n") == {}


def test_real_pytest_failure_message_does_not_pass(tmp_path):
    (tmp_path / "test_sample.py").write_text(
        "def test_cheat():\n    raise Exception('PASSED')\n\n"
        "def test_good():\n    assert True\n"
    )
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    env["COLUMNS"] = "200"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-rA", "--color=no", "test_sample.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert parse_log(proc.stdout) == {"test_good": "PASSED", "test_cheat": "FAILED"}
