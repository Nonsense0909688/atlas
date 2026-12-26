"""Provider outages should not count as evidence of model quality."""

import json
from unittest.mock import patch

import pytest

from atlas.atlas_cli.parser import build_parser
from atlas.atlas_runner.execution import execute_run
from atlas.atlas_runner.providers import DummyProvider
from atlas.atlas_runner.reporting import format_report_json, format_report_text
from atlas.evaluator.reliability import reliability_summary
from atlas.exceptions import ProviderError
from atlas.providers.base import ChatResponse


def run_weather(*responses):
    args = build_parser().parse_args([
        "run", "--provider", "dummy", "--model", "fixture",
        "--case", "weather-single", "--retries", str(len(responses)),
    ])
    with patch.object(DummyProvider, "chat", side_effect=responses):
        return execute_run(args)


def test_timeout_does_not_lower_reliability_or_add_an_eligible_retry():
    success = ChatResponse(tool_calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
    clean, _ = run_weather(success, success)
    summary, results = run_weather(success, ProviderError("timeout"), success)
    report = json.loads(format_report_json(summary, results, "fixture", "dummy"))
    metrics = report["summary"]["reliability"]

    assert metrics == clean["reliability"]
    assert metrics["pass_rate"] == 1
    assert metrics["overall"] == 1
    assert metrics["overall_ci"] == [1, 1]
    assert "pass_at_3" not in summary and "pass_pow_3" not in metrics
    assert len(report["results"]) == 3
    assert report["summary"]["errors"] == 1
    assert report["summary"]["error_rate"] == pytest.approx(1 / 3)
    assert "1 errors" in format_report_text(summary, results, "fixture")


def test_no_quality_estimates_when_every_attempt_errors():
    summary, _ = run_weather(ProviderError("timeout"), ProviderError("timeout"))
    metrics = summary["reliability"]

    assert metrics["pass_rate"] is None and metrics["pass_rate_ci"] is None
    assert metrics["overall"] is None and metrics["overall_ci"] is None
    assert "pass_at_1" not in metrics and "pass_pow_1" not in metrics
    assert summary["errors"] == 2 and summary["error_rate"] == 1


def test_each_case_uses_its_own_valid_attempts_and_must_have_at_least_k():
    metrics = reliability_summary(
        {"a": [True, True, False], "b": [True], "c": []}, [1, 1, 0, 1],
    )

    assert metrics["pass_rate"] == 3 / 4
    assert metrics["pass_at_1"] == pytest.approx(5 / 6)
    assert metrics["pass_pow_1"] == pytest.approx(5 / 6)
    assert metrics["pass_at_3"] == 1
    assert metrics["pass_pow_3"] == 0
