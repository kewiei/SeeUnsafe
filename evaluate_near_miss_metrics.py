import argparse
import csv
import re
from pathlib import Path


TRACKED_VIDEO_PREFIX = "Tracked Video: "
VIDEO_CLASS_PATTERN = re.compile(r"^\s*Video Class:\s*(\d+)\b", re.MULTILINE)
CLASS_NAMES = {
    0: "normal",
    1: "near_miss",
    2: "collision",
}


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
    parsed_sections: list[tuple[str, int | None]] = []

    for section in sections[1:]:
        lines = section.splitlines()
        if not lines:
            continue

        tracked_path = lines[0].strip()
        normalized_name = normalize_video_name(tracked_path)
        raw_predictions = [int(value) for value in VIDEO_CLASS_PATTERN.findall(section)]
        aggregated = aggregate_prediction(raw_predictions)
        parsed_sections.append((normalized_name, aggregated))

        if aggregated is None:
            continue

        predictions_by_video[normalized_name] = aggregated

    warnings: list[str] = []
    videos_with_later_prediction: set[str] = set()
    for normalized_name, aggregated in reversed(parsed_sections):
        if aggregated is None:
            if normalized_name not in videos_with_later_prediction:
                warnings.append(f"{answer_path.name}: no Video Class found for {normalized_name}")
        else:
            videos_with_later_prediction.add(normalized_name)

    warnings.reverse()
    return predictions_by_video, warnings


def compute_metrics(labels: dict[str, int], predictions: dict[str, int]) -> dict[str, float | int]:
    common_files = sorted(set(labels) & set(predictions))

    correct = 0
    class_counts = {
        class_id: {"tp": 0, "fp": 0, "fn": 0}
        for class_id in CLASS_NAMES
    }

    for filename in common_files:
        gold = labels[filename]
        pred = predictions[filename]

        if pred == gold:
            correct += 1

        for class_id, counts in class_counts.items():
            if pred == class_id and gold == class_id:
                counts["tp"] += 1
            elif pred == class_id:
                counts["fp"] += 1
            elif gold == class_id:
                counts["fn"] += 1

    total = len(common_files)
    metrics: dict[str, float | int] = {
        "matched": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
    }

    for class_id, class_name in CLASS_NAMES.items():
        counts = class_counts[class_id]
        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

        metrics[f"{class_name}_precision"] = precision
        metrics[f"{class_name}_recall"] = recall
        metrics[f"{class_name}_f1"] = (
            2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        )
        metrics[f"{class_name}_tp"] = tp
        metrics[f"{class_name}_fp"] = fp
        metrics[f"{class_name}_fn"] = fn

    # Preserve the original near-miss keys for callers using this function directly.
    metrics["nm_precision"] = metrics["near_miss_precision"]
    metrics["nm_f1"] = metrics["near_miss_f1"]
    metrics["tp"] = metrics["near_miss_tp"]
    metrics["fp"] = metrics["near_miss_fp"]
    metrics["fn"] = metrics["near_miss_fn"]
    return metrics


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

    print(
        f"{'Model':<30} "
        f"{'Acc.':>8} "
        f"{'Normal Prec.':>13} {'Normal F1':>11} "
        f"{'NM Prec.':>10} {'NM F1':>8} "
        f"{'Collision Prec.':>16} {'Collision F1':>14} "
        f"{'Matched':>8}"
    )

    all_warnings: list[str] = []
    for answer_path in answer_files:
        predictions, warnings = parse_answer_file(answer_path)
        all_warnings.extend(warnings)
        metrics = compute_metrics(labels, predictions)

        model_name = answer_path.stem.replace("answer_", "")
        print(
            f"{model_name:<30} "
            f"{format_pct(metrics['accuracy']):>8} "
            f"{format_pct(metrics['normal_precision']):>13} "
            f"{format_pct(metrics['normal_f1']):>11} "
            f"{format_pct(metrics['nm_precision']):>10} "
            f"{format_pct(metrics['nm_f1']):>8} "
            f"{format_pct(metrics['collision_precision']):>16} "
            f"{format_pct(metrics['collision_f1']):>14} "
            f"{metrics['matched']:>8}"
        )

        missing_labels = sorted(set(predictions) - set(labels))
        if missing_labels:
            all_warnings.append(
                f"{answer_path.name}: {len(missing_labels)} predictions not found in labels: {missing_labels}"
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
