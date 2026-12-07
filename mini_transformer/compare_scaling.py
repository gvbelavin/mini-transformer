"""Compare fixed-budget model sizes on the same held-out tasks."""

import argparse
import json
from pathlib import Path

import torch

from compare_practice import rates
from data import file_hash, jsonl, load_prepared
from evaluate_generalization import results
from functional import grade
from model import MODEL_SIZES
from trainer import cuda_device, load_model, read_state


def compare(prepared, original, small, wide, out, large=None):
    _, _, valid, manifest = load_prepared(prepared)
    test_path = prepared / "test.jsonl"
    if file_hash(test_path) != manifest["generalization"]["test_sha256"]:
        raise ValueError("Отложенная тестовая выборка изменилась")
    test = list(jsonl(test_path))
    if not all(grade(row["code"], row) for row in valid + test):
        raise ValueError("Проверяющий интерпретатор не согласен с одним из эталонов")
    _, _, old, _ = load_prepared(original)
    directories = {"small": small, "wide": wide}
    if large is not None:
        directories["large"] = large
    states = {name: read_state(directory / "latest.pt")
              for name, directory in directories.items()}
    shared = ("dataset", "seed", "batch_size", "accumulation", "fixed_steps", "tokens_seen",
              "epoch", "offset")
    base = states["small"]
    if any(state["run"][key] != base["run"][key]
           for state in states.values() for key in shared):
        raise ValueError("Модели обработали разные последовательности тренировочных данных")
    dataset = {name: file_hash(prepared / name)
               for name in ("manifest.json", "train.jsonl", "valid.jsonl", "tokenizer.json")}
    for state in states.values():
        run = state["run"]
        if (run["warm_start"] is not None or not run["functional_validation"]
                or not run["fixed_steps"] or run["fixed_steps"] != state["optimizer"]["step"]
                or run["dataset"] != dataset):
            raise ValueError("Требуются завершённые прогоны с нуля и фиксированным бюджетом")
    if any(state["merges"] != base["merges"] for state in states.values()):
        raise ValueError("Токенизаторы должны совпадать")
    for tag in directories:
        width, heads = MODEL_SIZES[tag]
        cfg = states[tag]["config"]
        if (cfg["width"], cfg["heads"], cfg["layers"], cfg["context"]) != (width, heads, 6, 512):
            raise ValueError("Архитектура не соответствует сравниваемому размеру")

    device = cuda_device()
    report = {
        "device": torch.cuda.get_device_name(device),
        "training_pairs": manifest["counts"]["train"]["accepted"],
        "steps_per_model": states["small"]["optimizer"]["step"],
        "training_input_tokens_per_model": states["small"]["run"]["tokens_seen"],
        "protocol": "Same seed, data order and non-padding input token count. Both models start from "
                    "random weights and are compared after the same update count. One greedy generation "
                    "per functional task, graded by the same bounded Python interpreter.",
        "runs": {},
    }
    for name, state in states.items():
        model, tokenizer, _ = load_model(state, device)
        run = state["run"]
        test_result = results(model, tokenizer, test)
        original_result = rates(model, tokenizer, old, is_practice=False)
        history = list(jsonl(directories[name] / "metrics.jsonl"))
        report["runs"][name] = {
            "parameters": sum(value.numel() for value in state["weights"].values()),
            "config": state["config"], "training_elapsed_seconds": run["elapsed"],
            "training_probe": run["probe"], "last_validation": history[-1],
            "test": test_result, "original_validation_syntax": original_result["counts"],
            "original_validation_loss": original_result["loss"], "training_log": history,
        }
        print(name, test_result["groups"], original_result["counts"]["all"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "original", "small", "wide", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--large", type=Path)
    args = parser.parse_args()
    compare(args.prepared, args.original, args.small, args.wide, args.out, args.large)
