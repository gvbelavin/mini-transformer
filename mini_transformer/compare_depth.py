"""Compare warm-started Transformer depths at the same training-token budget."""

import argparse
from pathlib import Path

import torch

from audit_overfitting import audit
from data import file_hash, jsonl
from trainer import cuda_device, read_state, restore


def describe(checkpoint):
    state = read_state(checkpoint)
    return {
        "parameters": sum(value.numel() for value in state["weights"].values()),
        "config": state["config"],
        "merges": state["merges"],
        "step": state["optimizer"]["step"],
        "learning_rate": state["optimizer"].get("lr"),
        "run": state["run"],
    }


def check_initial_logits(original, expanded, device):
    original_model, _, _ = restore(original, device)
    expanded_model, _, _ = restore(expanded, device)
    sizes = [1, 21, 128, original_model.config.context]
    generator = torch.Generator(device=device).manual_seed(42)
    for size in sizes:
        ids = torch.randint(original_model.config.vocab, (2, size), device=device,
                            generator=generator)
        torch.testing.assert_close(original_model.forward(ids), expanded_model.forward(ids),
                                   atol=0, rtol=0)
    return sizes


def compare(prepared, original, expanded, control_run, deeper_run, out):
    directories = {"six_layers": control_run, "twelve_layers": deeper_run}
    checkpoints = {label: directory / "latest.pt" for label, directory in directories.items()}
    parents = {"six_layers": original, "twelve_layers": expanded}
    initial = {label: describe(path) for label, path in parents.items()}
    final = {label: describe(path) for label, path in checkpoints.items()}
    control, deeper = (final[label] for label in directories)
    dataset = {name: file_hash(prepared / name)
               for name in ("manifest.json", "train.jsonl", "valid.jsonl", "tokenizer.json")}
    shared = ("dataset", "seed", "batch_size", "accumulation", "fixed_steps",
              "tokens_seen", "epoch", "offset", "paired_batches", "paired_validation",
              "functional_validation")
    if any(control["run"][key] != deeper["run"][key] for key in shared):
        raise ValueError("У прогонов различаются порядок данных или настройки обучения")
    if control["learning_rate"] != deeper["learning_rate"]:
        raise ValueError("Скорость обучения различается")
    if any(control["config"][key] != deeper["config"][key]
           for key in control["config"] if key != "layers"):
        raise ValueError("Архитектуры различаются помимо глубины")
    if initial["twelve_layers"]["run"]["expanded_from"]["sha256"] != file_hash(original):
        raise ValueError("Глубокая модель создана из другого исходного файла")

    device = cuda_device()
    comparison = {
        "protocol": "Same starting function, new AdamW state in both branches, same data order, "
                    "and same update and non-padding input-token count. Compare final snapshots.",
        "device": torch.cuda.get_device_name(device),
        "initial_logit_matches_at_sequence_lengths": check_initial_logits(original, expanded, device),
        "updates_per_run": control["step"],
        "training_input_tokens_per_run": control["run"]["tokens_seen"],
        "learning_rate": control["learning_rate"],
        "dataset_sha256": dataset,
        "runs": {},
    }
    for label, layers in (("six_layers", 6), ("twelve_layers", 12)):
        state = final[label]
        run = state["run"]
        warm_start = {"sha256": file_hash(parents[label]), "step": initial[label]["step"]}
        if (state["config"]["layers"] != layers or state["config"] != initial[label]["config"]
                or state["merges"] != initial[label]["merges"] or run["dataset"] != dataset
                or run["warm_start"] != warm_start
                or not run["fixed_steps"] or run["fixed_steps"] != state["step"]):
            raise ValueError(f"Контрольная точка {label} не соответствует протоколу")
        history = list(jsonl(directories[label] / "metrics.jsonl"))
        if not history or history[-1]["step"] != state["step"]:
            raise ValueError(f"Журнал {label} не совпадает с последней точкой")
        comparison["runs"][label] = {
            "parameters": state["parameters"],
            "config": state["config"],
            "training_elapsed_seconds": run["elapsed"],
            "training_probe": run["probe"],
            "training_log": history,
        }
    audit(prepared, {"initial": original, **checkpoints}, out, comparison=comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "original", "expanded", "control-run", "deeper-run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.prepared, args.original, args.expanded, args.control_run, args.deeper_run, args.out)
