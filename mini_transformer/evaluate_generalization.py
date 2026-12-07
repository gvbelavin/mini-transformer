"""Compare two checkpoints using first-attempt functional tests."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from compare_practice import generations, parsed_function, rates
from data import file_hash, jsonl, load_prepared
from functional import grade
from trainer import cuda_device, restore


def results(model, tokenizer, rows, *, max_new=128):
    groups = defaultdict(lambda: {"tasks": 0, "valid_python": 0, "passed": 0})
    examples = []
    for row, (code, ended) in zip(rows, generations(model, tokenizer, rows, max_new=max_new)):
        syntax, _ = parsed_function(code)
        passed = grade(code, row)
        for key in ("all", row["category"]):
            counts = groups[key]
            counts["tasks"] += 1
            counts["valid_python"] += int(syntax)
            counts["passed"] += int(passed)
        if passed and len(examples) < 8:
            examples.append({"prompt": row["prompt"], "signature": row["signature"], "code": code,
                             "tests_passed": len(row["cases"]), "ended_at_eos": ended})
    return {"groups": dict(groups), "examples": examples}


def test_rows(prepared, expected_hash):
    test_path = prepared / "test.jsonl"
    if file_hash(test_path) != expected_hash:
        raise ValueError("Отложенная тестовая выборка изменилась")
    return list(jsonl(test_path))


def evaluate(prepared, original, run, out, previous=None):
    _, _, valid, manifest = load_prepared(prepared)
    test = test_rows(prepared, manifest["generalization"]["test_sha256"])
    previous_test = []
    if previous is not None:
        previous_test = test_rows(previous, manifest["composition"]["previous_test_sha256"])
    _, _, old, _ = load_prepared(original)
    if not all(grade(row["code"], row) for row in valid + test + previous_test):
        raise ValueError("Проверяющий интерпретатор не согласен с одним из эталонов")
    report = {
        "training_pairs": manifest["counts"]["train"]["accepted"],
        "dataset": manifest["generalization"],
        "protocol": "One greedy generation per prompt. All test cases must pass in a bounded "
                    "interpreter supporting a subset of Python. Unsupported programs count as failures.",
        "runs": {},
        "training_log": list(jsonl(run / "metrics.jsonl")),
    }
    for key in ("composition", "global_training"):
        if key in manifest:
            report[key] = manifest[key]
    for name in ("initial", "best"):
        model, tokenizer, state = restore(run / (name + ".pt"), cuda_device())
        selection = results(model, tokenizer, valid)
        final = results(model, tokenizer, test)
        original_result = rates(model, tokenizer, old, is_practice=False)
        original_syntax = original_result["counts"]
        report["runs"][name] = {
            "step": state["optimizer"]["step"],
            "logged_selection_passes_on_training_suite": state["run"]["best_passes"],
            "selection": selection["groups"]["all"],
            "test": final,
            "original_validation_syntax": original_syntax,
            "original_validation_loss": original_result["loss"],
        }
        print(name, final["groups"], original_syntax["all"], flush=True)
        if previous_test:
            regression = results(model, tokenizer, previous_test)
            report["runs"][name]["previous_test"] = regression
            print(name, "previous_test", regression["groups"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "original", "run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    evaluate(args.prepared, args.original, args.run, args.out, args.previous)
