import json
import re
from pathlib import Path


RAW_DIR = Path("data/experiments/raw")
OUTPUT_DIR = Path("data/experiments")


def load_notebook(filename):
    path = RAW_DIR / filename

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_cell_output(notebook, cell_index):
    cell = notebook["cells"][cell_index]
    outputs = []

    for output in cell.get("outputs", []):
        if "text" in output:
            outputs.append("".join(output["text"]))

        elif "data" in output:
            text = output["data"].get("text/plain", "")
            outputs.append("".join(text))

    return "\n".join(outputs)


def extract_metrics(text):
    matrix = re.search(
        r"\[\[\s*(\d+)\s+(\d+)\s*\]"
        r"\s*\[\s*(\d+)\s+(\d+)\s*\]\]",
        text
    )

    if matrix is None:
        raise ValueError("Confusion matrix not found")

    tn, fp, fn, tp = map(int, matrix.groups())

    ap = re.search(
        r"Average Precision:\s*([\d.]+)", text
    )

    auc = re.search(
        r"ROC-AUC:\s*([\d.]+)", text
    )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    accuracy = (tp + tn) / (tp + tn + fp + fn)

    return {
        "metrics": {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "roc_auc": float(auc.group(1)) if auc else None,
            "average_precision": float(ap.group(1)) if ap else None
        },
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        }
    }
    

def build_experiment(
    notebook,
    filename,
    cell_index,
    experiment_id,
    model,
    configuration,
    split,
    threshold
):
    output = get_cell_output(notebook, cell_index)
    results = extract_metrics(output)

    return {
        "experiment_id": experiment_id,
        "dataset": "PaySim",
        "model": model,
        "configuration": configuration,
        "evaluation_split": split,
        "threshold": threshold,
        "positive_label": 1,
        **results,
        "provenance": {
            "notebook": filename,
            "cell_index": cell_index
        }
    }
    

def build_threshold_record(
    experiment_id,
    threshold,
    tn,
    fp,
    fn,
    tp,
    filename,
    cell_index
):
    return {
        "experiment_id": experiment_id,
        "evaluation_split": "validation",
        "threshold": float(threshold),
        "metrics": {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": (
                2 * tp / (2 * tp + fp + fn)
                if 2 * tp + fp + fn else 0.0
            ),
            "accuracy": (tp + tn) / (tp + tn + fp + fn)
        },
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        },
        "provenance": {
            "notebook": filename,
            "cell_index": cell_index
        }
    }


def extract_printed_thresholds(
    notebook,
    filename,
    cell_index,
    experiment_id
):
    text = get_cell_output(notebook, cell_index)

    pattern = (
        r"Threshold:\s*([\d.]+)"
        r".*?TP:\s*(\d+)"
        r".*?FP:\s*(\d+)"
        r".*?FN:\s*(\d+)"
        r".*?TN:\s*(\d+)"
    )

    matches = re.findall(pattern, text, re.DOTALL)

    if not matches:
        raise ValueError(
            f"No threshold results found for {experiment_id}"
        )

    records = []

    for threshold, tp, fp, fn, tn in matches:
        records.append(
            build_threshold_record(
                experiment_id,
                float(threshold),
                int(tn),
                int(fp),
                int(fn),
                int(tp),
                filename,
                cell_index
            )
        )

    return records


def extract_table_thresholds(
    notebook,
    filename,
    cell_index,
    experiment_id,
    total_samples
):
    text = get_cell_output(notebook, cell_index)

    records = []

    for line in text.splitlines():
        parts = line.split()

        if len(parts) != 8 or not parts[0].isdigit():
            continue

        threshold = float(parts[1])

        tp = int(parts[5])
        fp = int(parts[6])
        fn = int(parts[7])

        tn = total_samples - tp - fp - fn

        records.append(
            build_threshold_record(
                experiment_id,
                threshold,
                tn,
                fp,
                fn,
                tp,
                filename,
                cell_index
            )
        )

    if not records:
        raise ValueError(
            f"No threshold results found for {experiment_id}"
        )

    return records

    
    
def main():
    logistic_file = "fraud_detection_logistic.ipynb"
    xgboost_file = "fraud_detection_xgboost.ipynb"

    logistic = load_notebook(logistic_file)
    xgboost = load_notebook(xgboost_file)

    specifications = [
        (
            logistic, logistic_file, 29,
            "lr_baseline", "Logistic Regression",
            "Unweighted baseline", "validation", 0.5
        ),
        (
            logistic, logistic_file, 39,
            "lr_weighted", "Logistic Regression",
            "Class weighted", "validation", 0.5
        ),
        (
            logistic, logistic_file, 48,
            "lr_log_amount", "Logistic Regression",
            "Log-transformed amount", "validation", 0.5
        ),
        (
            xgboost, xgboost_file, 14,
            "xgb_baseline", "XGBoost",
            "Baseline", "validation", 0.5
        ),
        (
            xgboost, xgboost_file, 19,
            "xgb_weight_10", "XGBoost",
            "scale_pos_weight=10", "validation", 0.5
        ),
        (
            xgboost, xgboost_file, 23,
            "xgb_weight_100", "XGBoost",
            "scale_pos_weight=100", "validation", 0.5
        ),
        (
            xgboost, xgboost_file, 48,
            "xgb_hour_tuned", "XGBoost",
            "Hour-of-day features, tuned threshold",
            "test", 0.30614158511161804
        )
    ]

    experiments = [
        build_experiment(*spec)
        for spec in specifications
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "experiments.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(experiments, file, indent=4)
    
    threshold_results = []

    threshold_results.extend(
        extract_printed_thresholds(
            logistic,
            logistic_file,
            34,
            "lr_baseline"
        )
    )

    threshold_results.extend(
        extract_printed_thresholds(
            xgboost,
            xgboost_file,
            15,
            "xgb_baseline"
        )
    )

    weighted_experiment = next(
        exp for exp in experiments
        if exp["experiment_id"] == "xgb_weight_100"
    )

    total_samples = sum(
        weighted_experiment["confusion_matrix"].values()
    )

    threshold_results.extend(
        extract_table_thresholds(
            xgboost,
            xgboost_file,
            24,
            "xgb_weight_100",
            total_samples
        )
    )

    threshold_path = OUTPUT_DIR / "threshold_results.json"

    with threshold_path.open("w", encoding="utf-8") as file:
        json.dump(threshold_results, file, indent=4)

    print(
        f"Extracted {len(threshold_results)} threshold records"
    )

    print(f"Extracted {len(experiments)} experiments")
    
    


if __name__ == "__main__":
    main()