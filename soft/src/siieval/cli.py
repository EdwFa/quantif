"""Command-line entry point for JSON protocol evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .domain import EvaluationRun, GTRecord, Requirement, RequirementPassport, TestCase
from .pipeline import evaluate
from .reporting import decision_to_json, decision_to_markdown


def load_protocol(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    passport = RequirementPassport(
        role=payload["passport"]["role"],
        protocol_id=payload["passport"].get("protocol_id", "json-protocol"),
        version=payload["passport"].get("version", "1"),
        population=payload["passport"].get("population"),
        reference_standard=payload["passport"].get("reference_standard"),
        unverified_excluded=payload["passport"].get("unverified_excluded", 0),
        min_center_cases=payload["passport"].get("min_center_cases", 30),
        requirements=tuple(Requirement(**item) for item in payload["passport"]["requirements"]),
    )
    cases = [TestCase(**item) for item in payload["cases"]]
    ground_truth = [GTRecord(**item) for item in payload["ground_truth"]]
    evaluation = EvaluationRun(**payload["evaluation"])
    return cases, ground_truth, evaluation, passport


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen diagnostic AI run.")
    parser.add_argument("protocol", type=Path, help="JSON protocol file")
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    parser.add_argument("--markdown", type=Path, help="Write Markdown report to this path")
    args = parser.parse_args()
    decision = evaluate(*load_protocol(args.protocol))
    if args.output:
        args.output.write_text(decision_to_json(decision), encoding="utf-8")
    else:
        print(decision_to_json(decision))
    if args.markdown:
        args.markdown.write_text(decision_to_markdown(decision), encoding="utf-8")


if __name__ == "__main__":
    main()
