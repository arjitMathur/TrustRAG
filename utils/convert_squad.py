from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def convert_squad(
    input_json: str | Path,
    output_csv: str | Path,
    limit: int | None = None,
    output_contexts: str | Path | None = None,
) -> pd.DataFrame:
    with Path(input_json).open("r", encoding="utf-8") as f:
        payload = json.load(f)

    rows = []
    contexts = []
    seen_contexts = set()
    for article in payload.get("data", []):
        for paragraph in article.get("paragraphs", []):
            context = paragraph.get("context", "")
            if context and context not in seen_contexts:
                contexts.append(context)
                seen_contexts.add(context)
            for qa in paragraph.get("qas", []):
                answers = qa.get("answers", [])
                if not answers:
                    continue
                rows.append(
                    {
                        "question": qa.get("question", ""),
                        "context": context,
                        "ground_truth": answers[0].get("text", ""),
                    }
                )
                if limit and len(rows) >= limit:
                    break
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    if output_contexts:
        Path(output_contexts).write_text("\n\n".join(contexts), encoding="utf-8")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert SQuAD JSON to TrustRAG QA CSV format")
    parser.add_argument("--input", required=True, help="Path to SQuAD train/dev JSON")
    parser.add_argument("--output", default="data/squad_qa.csv")
    parser.add_argument("--contexts-output", default=None, help="Optional text file containing unique SQuAD contexts")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = convert_squad(args.input, args.output, args.limit, args.contexts_output)
    print(f"Wrote {len(df)} rows to {args.output}")
    if args.contexts_output:
        print(f"Wrote contexts to {args.contexts_output}")
