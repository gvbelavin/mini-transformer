"""Compare first-attempt functional results on new and previous tasks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from compare_practice import generations
from data import file_hash, jsonl, load_prepared
from evaluate_generalization import results, test_rows
from functional import grade
from trainer import cuda_device, restore


def paired_results(model, tokenizer, rows):
    pairs = defaultdict(list)
    for row, (code, ended) in zip(rows, generations(model, tokenizer, rows, max_new=128)):
        pairs[row["pair"]].append({
            "pipeline": row["pipeline"], "prompt": row["prompt"], "signature": row["signature"],
            "code": code, "ended_at_eos": ended, "passed": grade(code, row),
        })
    if any(len(pair) != 2 or pair[0]["pipeline"][0] == pair[1]["pipeline"][0]
           for pair in pairs.values()):
        raise ValueError("Для каждой пары нужны два порядка операций")
    solved = [pair for pair in pairs.values() if all(item["passed"] for item in pair)]
    return {"tasks": len(rows), "passed": sum(item["passed"] for pair in pairs.values() for item in pair),
            "pairs": len(pairs), "passed_pairs": len(solved), "examples": solved[:4]}


def evaluate(prepared, base, previous, run, out):
    _, _, valid, manifest = load_prepared(prepared)
    _, _, _, base_manifest = load_prepared(base)
    groups = {
        "previous_validation": [row for row in valid if row["validation_group"] == "previous"],
        "pipeline_validation": [row for row in valid if row["validation_group"] == "pipelines"],
        "pipeline_test": test_rows(prepared, manifest["pipelines"]["test_sha256"]),
        "composition_regression": test_rows(base, manifest["pipelines"]["previous_test_sha256"]),
        "generalization_regression": test_rows(previous, base_manifest["composition"]["previous_test_sha256"]),
    }
    if not all(rows and all(grade(row["code"], row) for row in rows) for rows in groups.values()):
        raise ValueError("Отложенные задачи не прошли проверку эталонов")
    paired = {}
    if "ordering" in manifest:
        paired_path = prepared / "paired-test.jsonl"
        if file_hash(paired_path) != manifest["ordering"]["paired_test_sha256"]:
            raise ValueError("Отложенные пары изменились")
        paired = {
            "paired_validation": [row for row in valid if row["validation_group"] == "order_pairs"],
            "paired_test": list(jsonl(paired_path)),
        }
    if "diverse_order" in manifest:
        fresh_path = prepared / "diverse-paired-test.jsonl"
        if file_hash(fresh_path) != manifest["diverse_order"]["fresh_test_sha256"]:
            raise ValueError("Новые отложенные пары изменились")
        paired["fresh_paired_validation"] = [
            row for row in valid if row["validation_group"] == "diverse_pair_validation"]
        paired["fresh_paired_test"] = list(jsonl(fresh_path))
    if not all(rows and all(grade(row["code"], row) for row in rows) for rows in paired.values()):
        raise ValueError("Парные эталоны не прошли проверку")
    report = {
        "dataset": manifest["pipelines"],
        "training_pairs": manifest["counts"]["train"]["accepted"],
        "training_log": list(jsonl(run / "metrics.jsonl")),
        "protocol": "One greedy generation per task. The bounded Python interpreter must pass every "
                    "case. Entire operation triples and certain orders are held out in the new corpus.",
        "runs": {},
    }
    for key in ("ordering", "order_focus", "diverse_order", "order_contrast"):
        if key in manifest:
            report[key] = manifest[key]
    same_checkpoint = file_hash(run / "initial.pt") == file_hash(run / "best.pt")
    for name in ("initial", "best"):
        if name == "best" and same_checkpoint:
            report["runs"][name] = report["runs"]["initial"]
            print("best matches initial checkpoint", flush=True)
            break
        model, tokenizer, state = restore(run / (name + ".pt"), cuda_device())
        evaluated = {"step": state["optimizer"]["step"],
                     "logged_selection_passes": state["run"]["best_passes"]}
        for label, rows in groups.items():
            section = results(model, tokenizer, rows)
            evaluated[label] = section
            print(name, label, section["groups"], flush=True)
        for label, rows in paired.items():
            section = paired_results(model, tokenizer, rows)
            evaluated[label] = section
            print(name, label, {key: value for key, value in section.items() if key != "examples"},
                  flush=True)
        report["runs"][name] = evaluated
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "base", "previous", "run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.prepared, args.base, args.previous, args.run, args.out)
