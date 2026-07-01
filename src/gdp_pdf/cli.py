from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from gdp_pdf.config import load_config
from gdp_pdf.runner import Runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gdp-pdf")
    subcommands = parser.add_subparsers(dest="command", required=True)

    run = subcommands.add_parser("run", help="generate model responses")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--limit", type=int, help="only use the first N tasks")

    grade = subcommands.add_parser(
        "grade", help="grade saved responses against rubrics and report the score"
    )
    grade.add_argument("--config", type=Path, required=True)
    grade.add_argument("--limit", type=int, help="only use the first N tasks")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.limit is not None:
        config = dataclasses.replace(
            config, dataset=dataclasses.replace(config.dataset, limit=args.limit)
        )
    runner = Runner(config)

    if args.command == "run":
        runner.run()
    elif args.command == "grade":
        runner.grade()
    else:
        raise ValueError(f"unknown command: {args.command}")
