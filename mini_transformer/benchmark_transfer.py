"""Freeze and score a Russian Python benchmark for the local Transformer."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from data import ast_key, file_hash, jsonl, normalize
from evaluate_generalization import results, test_rows
from functional import grade
from trainer import cuda_device, restore


MIN_GAIN = 5
MAX_NEW_TOKENS = 128


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def freeze(reference, training, out):
    manifest = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
    expected_hash = manifest["generalization"]["test_sha256"]
    tasks = test_rows(reference, expected_hash)
    prompts, codes = set(), set()
    sources = []
    for path in training:
        sources.append({"dataset": path.parent.name, "sha256": file_hash(path)})
        for row in jsonl(path):
            prompts.add(normalize(row["prompt"]))
            codes.add(ast_key(ast.parse(row["code"])))
    rows, excluded = [], []
    for task in tasks:
        matches = []
        if normalize(task["prompt"]) in prompts:
            matches.append("normalized_prompt")
        if ast_key(ast.parse(task["code"])) in codes:
            matches.append("exact_reference_ast")
        if matches:
            excluded.append({"id": task["id"], "category": task["category"], "matches": matches})
            continue
        if not grade(task["code"], task):
            raise ValueError(f"Эталон не прошёл проверку для {task['id']}")
        rows.append({key: task[key] for key in ("id", "category", "prompt", "signature",
                                               "code", "cases")})
    groups = dict(Counter(row["category"] for row in rows))
    if not groups.get("unseen_family") or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Нет незнакомых семейств или идентификаторы задач повторяются")
    write_json(out, {"version": 1, "source_test_sha256": expected_hash,
                     "training_sources": sources, "excluded": excluded,
                     "groups": groups, "tasks": rows})
    print({"tasks": len(rows), "excluded": len(excluded), "groups": groups}, flush=True)


def score(suite, checkpoints, out):
    definition = json.loads(suite.read_text(encoding="utf-8"))
    if definition["version"] != 1:
        raise ValueError("Версия бенчмарка не поддерживается")
    device = cuda_device()
    runs = []
    for checkpoint in checkpoints:
        model, tokenizer, state = restore(checkpoint, device)
        rows = [{**task, "tokens": tokenizer.prompt(task["prompt"], task["signature"])}
                for task in definition["tasks"]]
        result = results(model, tokenizer, rows, max_new=MAX_NEW_TOKENS)
        for counts in result["groups"].values():
            counts["pass_at_1"] = counts["passed"] / counts["tasks"]
        runs.append({"checkpoint": checkpoint.name, "sha256": file_hash(checkpoint),
                     "step": state["optimizer"]["step"], "config": state["config"], **result})
        print(checkpoint.name, result["groups"], flush=True)
        del model, state
    report = {
        "benchmark_sha256": file_hash(suite),
        "protocol": "One greedy generation per prompt and signature. All tests must pass in the "
                    "bounded Python interpreter. Unsupported programs count as failures.",
        "max_new_tokens": MAX_NEW_TOKENS,
        "runs": runs,
    }
    if len(runs) >= 2:
        baseline, candidate = (run["groups"] for run in runs[:2])
        gain = candidate["all"]["passed"] - baseline["all"]["passed"]
        unseen = candidate["unseen_family"]["passed"]
        report["project_success"] = {"minimum_gain": MIN_GAIN, "actual_gain": gain,
                                     "minimum_unseen_solved": 1, "unseen_solved": unseen,
                                     "achieved": gain >= MIN_GAIN and unseen >= 1}
    write_json(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freezing = commands.add_parser("freeze")
    freezing.add_argument("--reference", type=Path, required=True)
    freezing.add_argument("--training", type=Path, nargs="+", required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("--suite", type=Path, required=True)
    scoring.add_argument("--checkpoint", type=Path, nargs="+", required=True,
                         help="Baseline, validation-selected candidate, and optional diagnostics")
    for command in (freezing, scoring):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.reference, args.training, args.out)
    else:
        score(args.suite, args.checkpoint, args.out)
