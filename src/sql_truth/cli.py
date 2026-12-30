"""Commands: download, split, generate, judge, report."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="sql_truth", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch questions and databases (about 800 MB)")
    commands.add_parser("split", help="fix the design and test databases in data/split.json")
    generate = commands.add_parser("generate", help="let a model write the queries")
    judge = commands.add_parser("judge", help="run the queries, judge them and apply the checks")
    for command in (generate, judge):
        command.add_argument("--model", choices=("3b", "1.5b"), default="3b")
        command.add_argument("--release", choices=("2025", "2026"), default="2025")
    generate.add_argument("--limit", type=int, help="only this many questions, to time a run")
    commands.add_parser("report", help="write the tables and figures")
    args = parser.parse_args()

    if args.command == "download":
        from sql_truth.modules.dataset.download import download

        print(f"{download()} databases ready")
    elif args.command == "split":
        from sql_truth.modules.dataset.split import build_split

        print(build_split())
    elif args.command == "generate":
        from sql_truth.modules.generation.service import generate as run_generation

        print(f"{run_generation(args.model, args.release, args.limit):.1f} seconds per question")
    elif args.command == "judge":
        from collections import Counter

        from sql_truth.modules.execution.service import judge_all

        print(dict(Counter(row["outcome"] for row in judge_all(args.model, args.release))))
    else:
        from sql_truth.modules.reporting.service import write_report_files

        write_report_files()


if __name__ == "__main__":
    main()
