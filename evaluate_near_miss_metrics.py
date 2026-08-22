import argparse
import csv
import re
from pathlib import Path


TRACKED_VIDEO_PREFIX = "Tracked Video: "
VIDEO_CLASS_PATTERN = re.compile(r"^\s*Video Class:\s*(\d+)\b", re.MULTILINE)
NEAR_MISS_CLASS = 1


def normalize_video_name(name: str) -> str:
    path_name = Path(name).name
    return path_name.replace("_track.mp4", ".mp4")


def load_labels(labels_path: Path) -> dict[str, int]:
    with labels_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["filename"]: int(row["label"]) for row in reader}


def aggregate_prediction(predictions: list[int]) -> int | None:
    if not predictions:
        return None
    return max(predictions)


def parse_answer_file(answer_path: Path) -> tuple[dict[str, int], list[str]]:
    text = answer_path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^Tracked Video:\s*", text)

    predictions_by_video: dict[str, int] = {}
    warnings: list[str] = []

    for section in sections[1:]:
        lines = section.splitlines()
        if not lines:
            continue

        tracked_path = lines[0].strip()
        normalized_name = normalize_video_name(tracked_path)
        raw_predictions = [int(value) for value in VIDEO_CLASS_PATTERN.findall(section)]
        aggregated = aggregate_prediction(raw_predictions)

        if aggregated is None:
            warnings.append(f"{answer_path.name}: no Video Class found for {normalized_name}")
            continue

        predictions_by_video[normalized_name] = aggregated

    return predictions_by_video, warnings


def compute_metrics(labels: dict[str, int], predictions: dict[str, int]) -> dict[str, float | int]:
    common_files = sorted(set(labels) & set(predictions))

    correct = 0
    tp = 0
    fp = 0
    fn = 0

    for filename in common_files:
        gold = labels[filename]
        pred = predictions[filename]

        if pred == gold:
            correct += 1
        if pred == NEAR_MISS_CLASS and gold == NEAR_MISS_CLASS:
            tp += 1
        elif pred == NEAR_MISS_CLASS and gold != NEAR_MISS_CLASS:
            fp += 1
        elif pred != NEAR_MISS_CLASS and gold == NEAR_MISS_CLASS:
            fn += 1

    total = len(common_files)
    accuracy = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "matched": total,
        "correct": correct,
        "accuracy": accuracy,
        "nm_precision": precision,
        "nm_f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def format_pct(value: float) -> str:
    return f"{value * 100:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare answer_*.txt predictions against manual_inspect_video_list.csv and report episode-level metrics."
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("/home/tianmu/gitroot/carla_video/manual_inspect_video_list.csv"),
        help="CSV file with filename,label columns.",
    )
    parser.add_argument(
        "--answers",
        type=Path,
        nargs="*",
        default=None,
        help="Optional answer files. Defaults to all answer_*.txt in the current directory.",
    )
    args = parser.parse_args()

    labels = load_labels(args.labels)
    answer_files = args.answers or sorted(Path(".").glob("answer_*.txt"))

    print(f"{'Model':<30} {'Acc.':>8} {'NM Prec.':>10} {'NM F1':>8} {'Matched':>8}")

    all_warnings: list[str] = []
    for answer_path in answer_files:
        predictions, warnings = parse_answer_file(answer_path)
        all_warnings.extend(warnings)
        metrics = compute_metrics(labels, predictions)

        model_name = answer_path.stem.replace("answer_", "")
        print(
            f"{model_name:<30} "
            f"{format_pct(metrics['accuracy']):>8} "
            f"{format_pct(metrics['nm_precision']):>10} "
            f"{format_pct(metrics['nm_f1']):>8} "
            f"{metrics['matched']:>8}"
        )

        missing_labels = sorted(set(predictions) - set(labels))
        if missing_labels:
            all_warnings.append(
                f"{answer_path.name}: {len(missing_labels)} predictions not found in labels, e.g. {missing_labels[:3]}"
            )

        missing_predictions = sorted(set(labels) - set(predictions))
        if missing_predictions:
            all_warnings.append(
                f"{answer_path.name}: missing predictions for {len(missing_predictions)} labeled files, e.g. {missing_predictions[:3]}"
            )

    if all_warnings:
        print("\nWarnings:")
        for warning in all_warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
