from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.rag.router import DEFAULT_SLICES_PATH, route_question


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query governed corpus memos or deterministic lapse model slices."
    )
    parser.add_argument(
        "question",
        help="Question about ASOP 56 / NAIC / GMWB rules or lapse model slices.",
    )
    parser.add_argument(
        "--slices-path",
        type=Path,
        default=DEFAULT_SLICES_PATH,
        help="Path to deterministic slice JSONL records.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Maximum number of corpus chunks to return.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.15,
        help="Minimum lexical score required for corpus grounding.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full RagResponse payload as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    response = route_question(
        question=args.question,
        slices_path=args.slices_path,
        top_k=args.top_k,
        min_score=args.min_score,
    )

    if args.json:
        print(json.dumps(response.to_dict(), indent=2, sort_keys=True))
    else:
        print(f"Route: {response.route} | Refused: {response.refused}")
        if response.refusal_reason:
            print(f"Reason: {response.refusal_reason}")
        print(f"\nAnswer:\n{response.answer}")
        if response.citations:
            print("\nCitations:")
            for cite in response.citations:
                print(
                    f"- {cite.source_path} | {cite.section_heading} "
                    f"({cite.chunk_id}, score={cite.score:.2f})"
                )

    return 2 if response.refused else 0


if __name__ == "__main__":
    sys.exit(main())