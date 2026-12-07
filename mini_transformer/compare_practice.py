"""Compare how two checkpoints generate code on the same held-out prompts."""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path

import torch

from data import load_prepared
from tokenizer import CODE, EOS, PAD
from trainer import cuda_device, restore, validation_loss


@torch.no_grad()
def decode_batch(model, tokenizer, prefixes, max_new):
    """Right padding is masked by causal attention on each selected position."""
    device = model.params.device
    context = model.config.context
    ids = torch.full((len(prefixes), context), PAD, device=device, dtype=torch.long)
    positions = [len(prefix) - 1 for prefix in prefixes]
    active = [i for i, prefix in enumerate(prefixes) if 0 < len(prefix) <= context]
    for i in active:
        ids[i, :len(prefixes[i])] = torch.tensor(prefixes[i], device=device)
    tokens = [[] for _ in prefixes]
    ended = [False] * len(prefixes)
    for _ in range(max_new):
        if not active:
            break
        indices = torch.tensor(active, device=device)
        last = torch.tensor([positions[i] for i in active], device=device)
        width = 1 + max(positions[i] for i in active)
        logits = model.forward(ids[indices, :width], output_positions=last)[:, 0]
        logits[:, (PAD, CODE)] = -torch.inf
        predicted = logits.argmax(-1)
        inside = last < context - 1
        ids[indices[inside], last[inside] + 1] = predicted[inside]
        next_active = []
        for i, token in zip(active, predicted.tolist()):
            if token == EOS:
                ended[i] = True
                continue
            tokens[i].append(token)
            positions[i] += 1
            if positions[i] < context:
                next_active.append(i)
        active = next_active
    result = []
    for ids_out, complete in zip(tokens, ended):
        try:
            result.append((tokenizer.decode(ids_out), complete))
        except UnicodeDecodeError:
            result.append((None, complete))
    return result


def generations(model, tokenizer, rows, max_new=256):
    indexed = sorted(enumerate(rows), key=lambda pair: len(pair[1]["tokens"]))
    result = [None] * len(rows)
    for start in range(0, len(rows), 8):
        part = indexed[start:start + 8]
        prefixes = [tokenizer.prompt(row["prompt"], row["signature"]) for _, row in part]
        for (i, _), output in zip(part, decode_batch(model, tokenizer, prefixes, max_new)):
            result[i] = output
    return result


def parsed_function(code):
    if not code or not code.strip():
        return False, None
    try:
        tree = ast.parse(code)
        compile(tree, "<generated>", "exec")
    except (SyntaxError, ValueError):
        return False, None
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.FunctionDef):
        return True, tree.body[0]
    return True, None


def reference_match(fn, row):
    reference = ast.parse(row["code"]).body[0]
    if not row["signature"]:
        fn.name = reference.name
    return ast.dump(fn, include_attributes=False) == ast.dump(reference, include_attributes=False)


def rates(model, tokenizer, rows, *, is_practice):
    groups = defaultdict(lambda: {"prompts": 0, "valid_python": 0, "complete_functions": 0,
                                  "reference_matches": 0})
    outputs = generations(model, tokenizer, rows)
    examples = []
    for row, (code, ended) in zip(rows, outputs):
        valid, function = parsed_function(code)
        exact = is_practice and function is not None and reference_match(function, row)
        group_name = row.get("category") if is_practice else row["source"]
        for group in (groups["all"], groups[group_name]):
            group["prompts"] += 1
            group["valid_python"] += int(valid)
            group["complete_functions"] += int(function is not None and ended)
            group["reference_matches"] += int(exact)
        if is_practice and len(examples) < 8 and ended and exact:
            examples.append({"prompt": row["prompt"], "signature": row["signature"], "code": code})
    if not is_practice:
        for group in groups.values():
            del group["reference_matches"]
    return {"loss": validation_loss(model, rows, 2), "counts": dict(groups), "examples": examples}


def run(practice, original, before, after, out):
    _, _, practice_rows, meta = load_prepared(practice)
    _, _, original_rows, _ = load_prepared(original)
    report = {"device": torch.cuda.get_device_name(cuda_device()), "training": meta["practice"],
              "unique_training_pairs": meta["counts"]["train"]["accepted"],
              "match_method": "Parsed Python function AST equals the reference AST. "
                              "Function name may differ when the prompt has no requested signature.",
              "runs": {}}
    for name, path in (("before", before), ("after", after)):
        model, tokenizer, state = restore(path, cuda_device())
        report["runs"][name] = {
            "step": state["optimizer"]["step"],
            "new_practice": rates(model, tokenizer, practice_rows, is_practice=True),
            "original_validation": rates(model, tokenizer, original_rows, is_practice=False),
        }
        for section in ("new_practice", "original_validation"):
            print(name, section, report["runs"][name][section]["counts"]["all"], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("practice", "original", "before", "after", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.practice, args.original, args.before, args.after, args.out)
