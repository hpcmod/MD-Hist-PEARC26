from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANUAL_CSV = REPO_ROOT / "data" / "expert_reviews" / "md_hist_manual_extraction_30.csv"

MANUAL_COLS = {
    "article_id": "ArticleId",
    "article_type": "Article type (Original research, review, book, etc)",
    "aa_performed": "All-Atomic MD was performed",
    "total_independent_runs": "Total independent runs",
    "typical_run_simulation_length_ns": "Typical run simulation length, ns",
    "max_simulation_length_ns": "Max simulation length, ns",
    "total_simulation_length_ns": "Total simulation length, ns",
    "typical_atoms_count": "Typical atoms count",
    "max_atoms_count": "Max atoms count",
    "can_atoms_be_inferred": "Can natoms be inferred from article?",
    "can_simulation_length_be_inferred": "Can simulation length be inferred from article?",
}

SCORE_FIELDS = [
    "correct_relevant_atomistic_original_research",
    "correct_can_atoms_be_inferred",
    "correct_can_simulation_length_be_inferred",
    "total_independent_runs_within_20pct",
    "typical_run_simulation_length_within_20pct",
    "max_simulation_length_within_20pct",
    "total_simulation_length_within_20pct",
    "typical_atoms_count_within_20pct",
    "max_atoms_count_within_20pct",
    "typical_atoms_count_within_50pct",
    "max_atoms_count_within_50pct",
]

LENGTH_SCORE_FIELDS = [
    "typical_run_simulation_length_within_20pct",
    "max_simulation_length_within_20pct",
    "total_simulation_length_within_20pct",
]

ATOM_SCORE_FIELDS = [
    "typical_atoms_count_within_20pct",
    "max_atoms_count_within_20pct",
    "typical_atoms_count_within_50pct",
    "max_atoms_count_within_50pct",
]

IN_SCOPE_DEPENDENT_SCORE_FIELDS = [
    field
    for field in SCORE_FIELDS
    if field != "correct_relevant_atomistic_original_research"
]


@dataclass
class PredictionRef:
    article_id: int
    path: Path
    data: dict[str, Any] | None
    error: str | None = None


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if math.isnan(number):
        return None
    return number


def parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"yes", "true", "1", "y"}:
        return True
    if text in {"no", "false", "0", "n"}:
        return False
    return None


def bool_score(expected: bool | None, actual: bool | None) -> int | None:
    if expected is None:
        return None
    return int(actual == expected)


def within_relative_tolerance(
    expected: float | None,
    actual: float | None,
    tolerance: float,
) -> int | None:
    if expected is None:
        return None
    if actual is None:
        return 0
    if expected == 0:
        return int(actual == 0)
    return int(abs(actual - expected) / abs(expected) <= tolerance)


def apply_hierarchical_scoring(scores: dict[str, int | None]) -> dict[str, int | None]:
    hierarchical_scores = dict(scores)

    if hierarchical_scores["correct_relevant_atomistic_original_research"] == 0:
        for field in IN_SCOPE_DEPENDENT_SCORE_FIELDS:
            hierarchical_scores[field] = None
        return hierarchical_scores

    if hierarchical_scores["correct_can_atoms_be_inferred"] == 0:
        for field in ATOM_SCORE_FIELDS:
            hierarchical_scores[field] = None

    if hierarchical_scores["correct_can_simulation_length_be_inferred"] == 0:
        for field in LENGTH_SCORE_FIELDS:
            hierarchical_scores[field] = None

    return hierarchical_scores


def load_manual_rows(path: Path) -> dict[int, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = {}
        for row in csv.DictReader(f):
            article_id = int(float(row[MANUAL_COLS["article_id"]]))
            rows[article_id] = row
    return rows


def get_nested(data: dict[str, Any] | None, *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def normalize_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    if isinstance(value, str):
        return [part.strip().lower() for part in value.split(",") if part.strip()]
    return []


def manual_relevant_atomistic_original(row: dict[str, str]) -> bool | None:
    article_type = row.get(MANUAL_COLS["article_type"], "").strip().lower()
    aa_performed = parse_bool(row.get(MANUAL_COLS["aa_performed"]))
    if aa_performed is None and not article_type:
        return None
    return article_type == "original research" and aa_performed is True


def predicted_relevant_atomistic_original(prediction: dict[str, Any] | None) -> bool | None:
    if prediction is None:
        return None

    screening = prediction.get("screening")
    if not isinstance(screening, dict):
        return None

    is_original = screening.get("is_original_research")
    if not isinstance(is_original, bool):
        article_types = normalize_string_list(screening.get("article_type"))
        is_original = "original research" in article_types

    has_relevant = screening.get("has_relevant_atomistic_md")
    if not isinstance(has_relevant, bool):
        md_types = normalize_string_list(screening.get("md_simulation_types"))
        has_relevant = bool({"all-atomic", "united-atom"} & set(md_types))

    return bool(is_original and has_relevant)


def score_article(article_id: int, manual: dict[str, str], prediction: PredictionRef) -> dict[str, Any]:
    data = prediction.data
    summary = get_nested(data, "summary_metrics")

    expected_relevant = manual_relevant_atomistic_original(manual)
    predicted_relevant = predicted_relevant_atomistic_original(data)
    expected_atoms_infer = parse_bool(manual.get(MANUAL_COLS["can_atoms_be_inferred"]))
    expected_length_infer = parse_bool(manual.get(MANUAL_COLS["can_simulation_length_be_inferred"]))

    raw_scores: dict[str, int | None] = {
        "correct_relevant_atomistic_original_research": bool_score(
            expected_relevant, predicted_relevant
        ),
        "correct_can_atoms_be_inferred": bool_score(
            expected_atoms_infer,
            get_nested(summary, "can_atoms_be_inferred"),
        ),
        "correct_can_simulation_length_be_inferred": bool_score(
            expected_length_infer,
            get_nested(summary, "can_simulation_length_be_inferred"),
        ),
        "total_independent_runs_within_20pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["total_independent_runs"])),
            parse_float(get_nested(summary, "total_independent_runs")),
            0.20,
        ),
        "typical_run_simulation_length_within_20pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["typical_run_simulation_length_ns"])),
            parse_float(get_nested(summary, "typical_run_simulation_length_ns")),
            0.20,
        ),
        "max_simulation_length_within_20pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["max_simulation_length_ns"])),
            parse_float(get_nested(summary, "max_simulation_length_ns")),
            0.20,
        ),
        "total_simulation_length_within_20pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["total_simulation_length_ns"])),
            parse_float(get_nested(summary, "total_simulation_length_ns")),
            0.20,
        ),
        "typical_atoms_count_within_20pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["typical_atoms_count"])),
            parse_float(get_nested(summary, "typical_atoms_count")),
            0.20,
        ),
        "max_atoms_count_within_20pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["max_atoms_count"])),
            parse_float(get_nested(summary, "max_atoms_count")),
            0.20,
        ),
        "typical_atoms_count_within_50pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["typical_atoms_count"])),
            parse_float(get_nested(summary, "typical_atoms_count")),
            0.50,
        ),
        "max_atoms_count_within_50pct": within_relative_tolerance(
            parse_float(manual.get(MANUAL_COLS["max_atoms_count"])),
            parse_float(get_nested(summary, "max_atoms_count")),
            0.50,
        ),
    }
    scores = apply_hierarchical_scoring(raw_scores)

    applicable_scores = [score for score in scores.values() if score is not None]
    total_accuracy = (
        sum(applicable_scores) / len(applicable_scores) if applicable_scores else None
    )

    row: dict[str, Any] = {
        "article_id": article_id,
        "prediction_path": str(prediction.path) if prediction.path else "",
        "prediction_error": prediction.error or "",
        "expected_relevant_atomistic_original_research": expected_relevant,
        "predicted_relevant_atomistic_original_research": predicted_relevant,
        "expected_can_atoms_be_inferred": expected_atoms_infer,
        "predicted_can_atoms_be_inferred": get_nested(summary, "can_atoms_be_inferred"),
        "expected_can_simulation_length_be_inferred": expected_length_infer,
        "predicted_can_simulation_length_be_inferred": get_nested(
            summary, "can_simulation_length_be_inferred"
        ),
        "expected_total_independent_runs": parse_float(
            manual.get(MANUAL_COLS["total_independent_runs"])
        ),
        "predicted_total_independent_runs": parse_float(
            get_nested(summary, "total_independent_runs")
        ),
        "expected_typical_run_simulation_length_ns": parse_float(
            manual.get(MANUAL_COLS["typical_run_simulation_length_ns"])
        ),
        "predicted_typical_run_simulation_length_ns": parse_float(
            get_nested(summary, "typical_run_simulation_length_ns")
        ),
        "expected_max_simulation_length_ns": parse_float(
            manual.get(MANUAL_COLS["max_simulation_length_ns"])
        ),
        "predicted_max_simulation_length_ns": parse_float(
            get_nested(summary, "max_simulation_length_ns")
        ),
        "expected_total_simulation_length_ns": parse_float(
            manual.get(MANUAL_COLS["total_simulation_length_ns"])
        ),
        "predicted_total_simulation_length_ns": parse_float(
            get_nested(summary, "total_simulation_length_ns")
        ),
        "expected_typical_atoms_count": parse_float(
            manual.get(MANUAL_COLS["typical_atoms_count"])
        ),
        "predicted_typical_atoms_count": parse_float(
            get_nested(summary, "typical_atoms_count")
        ),
        "expected_max_atoms_count": parse_float(manual.get(MANUAL_COLS["max_atoms_count"])),
        "predicted_max_atoms_count": parse_float(get_nested(summary, "max_atoms_count")),
        **{f"raw_{field}": value for field, value in raw_scores.items()},
        **scores,
        "score_count": len(applicable_scores),
        "total_accuracy_score": total_accuracy,
    }
    return row


def find_prediction(predictions_dir: Path, article_id: int) -> PredictionRef:
    candidates = [
        predictions_dir / f"a{article_id}" / "parsed.json",
        predictions_dir / f"a{article_id}_fixed.json",
        predictions_dir / f"a{article_id}_raw.json",
        predictions_dir / f"a{article_id}.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                data = load_json(path)
                if path.name.endswith("_raw.json") and isinstance(data, dict) and "result" in data:
                    data = data["result"]
            except Exception as exc:
                return PredictionRef(article_id=article_id, path=path, data=None, error=str(exc))
            return PredictionRef(article_id=article_id, path=path, data=data)
    return PredictionRef(
        article_id=article_id,
        path=candidates[0],
        data=None,
        error="prediction_not_found",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "articles_scored": len(rows),
        "mean_total_accuracy_score": mean(
            row.get("total_accuracy_score") for row in rows
        ),
        "criteria": {},
    }
    for field in SCORE_FIELDS:
        values = [row[field] for row in rows if row.get(field) is not None]
        summary["criteria"][field] = {
            "applicable_count": len(values),
            "correct_count": int(sum(values)),
            "mean_score": mean(values),
        }
    return summary


def mean(values: Any) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score existing extraction JSON files against expert manual review data."
    )
    parser.add_argument(
        "--manual-csv",
        type=Path,
        default=DEFAULT_MANUAL_CSV,
        help="Manual extraction CSV containing expert reference values.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Local-model run directory containing a<article_id>/parsed.json files.",
    )
    parser.add_argument(
        "--predictions-dir",
        "--openai-results-dir",
        type=Path,
        dest="predictions_dir",
        help=(
            "Prediction directory. Supports local run layout a<id>/parsed.json "
            "and OpenAI-style a<id>_fixed.json or a<id>_raw.json."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for scores.csv and summary.json. Defaults to <run-dir>/evaluation.",
    )
    parser.add_argument(
        "--no-rerun",
        action="store_true",
        help="Accepted for workflow clarity; this evaluator never reruns LLM extraction.",
    )
    parser.add_argument(
        "--include-missing",
        action="store_true",
        help="Score manual rows even when prediction JSON is missing; missing predictions score as failures.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.run_dir is None and args.predictions_dir is None:
        parser.error("Provide --run-dir or --predictions-dir.")

    predictions_dir = (args.predictions_dir or args.run_dir).resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else ((args.run_dir or predictions_dir).resolve() / "evaluation")
    )

    manual_rows = load_manual_rows(args.manual_csv.resolve())
    rows = []
    for article_id, manual in sorted(manual_rows.items()):
        prediction = find_prediction(predictions_dir, article_id)
        if prediction.error == "prediction_not_found" and not args.include_missing:
            continue
        rows.append(score_article(article_id, manual, prediction))

    write_csv(output_dir / "scores.csv", rows)
    summary = summarize(rows)
    save_json(output_dir / "summary.json", summary)

    print(f"Scored {len(rows)} article(s) from {predictions_dir}")
    print(f"Mean total accuracy score: {summary['mean_total_accuracy_score']}")
    print(f"Wrote {output_dir / 'scores.csv'}")
    print(f"Wrote {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
