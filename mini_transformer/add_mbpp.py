"""Extend the prepared Magicoder data with translated short MBPP tasks."""

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

from data import CYRILLIC, digest, extract_function, file_hash, jsonl, load_prepared, normalize, write_jsonl
from prepare_magicoder import benchmark_keys, function_parts, translate


SOURCE = "https://huggingface.co/datasets/google-research-datasets/mbpp"
REVISION = "f82046ba5aabbbb427dbfd38a254d26bff08b533"


def build(base, mbpp, benchmark, model_dir, out):
    bpe, train, valid, manifest = load_prepared(base)
    train = [{**row, "source": "magicoder"} for row in train]
    valid = [{**row, "source": "magicoder"} for row in valid]
    benchmark_prompts, benchmark_names, known_functions = benchmark_keys(benchmark)
    known_prompts = benchmark_prompts | {normalize(row["prompt"]) for row in train + valid}
    for row in train + valid:
        tree = ast.parse(row["code"])
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        _, key, _ = function_parts(fn)
        known_functions.add(key)

    counts = Counter()
    selected = []
    seen_english = set()
    for source in jsonl(mbpp):
        counts["read"] += 1
        english = source["text"].strip()
        extracted, rejected = extract_function(source["code"])
        if rejected:
            counts[rejected] += 1
            continue
        _, tree, fn = extracted
        if any(isinstance(node, ast.FunctionDef) and node.decorator_list for node in tree.body):
            counts["decorated"] += 1
            continue
        code = ast.unparse(tree) + "\n"
        name, key, signature = function_parts(fn)
        if name in benchmark_names or key in known_functions or normalize(english) in seen_english:
            counts["overlap_or_duplicate"] += 1
            continue
        known_functions.add(key)
        seen_english.add(normalize(english))
        selected.append({"id": f"mbpp-{source['task_id']}", "english": english,
                         "code": code, "signature": signature})

    out.mkdir(parents=True, exist_ok=True)
    russian = translate(selected, model_dir, out / "translations.jsonl", batch_size=96)
    for row in selected:
        prompt = russian[row["id"]]["russian"]
        key = normalize(prompt)
        if len(prompt) < 15 or not CYRILLIC.search(prompt) or key in known_prompts:
            counts["translation_or_duplicate"] += 1
            continue
        known_prompts.add(key)
        key = int(digest(row["id"])[:8], 16)
        signature = row["signature"] if (key // 10) % 2 == 0 else None
        tokens = bpe.example(prompt, row["code"], signature)
        if len(tokens["tokens"]) > 513:
            counts["context"] += 1
            continue
        example = {"id": row["id"], "source": "mbpp", "prompt": prompt, "code": row["code"],
                   "signature": signature, **tokens}
        if key % 10 == 0:
            valid.append(example)
            counts["valid_added"] += 1
        else:
            train.append(example)
            counts["train_added"] += 1

    shutil.copyfile(base / "tokenizer.json", out / "tokenizer.json")
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "valid.jsonl", valid)
    manifest["supplement"] = {"source": SOURCE, "author": "Google Research", "license": "CC BY 4.0",
                              "revision": REVISION, "sha256": file_hash(mbpp),
                              "changes": "Translated short prompts, standardized code formatting, "
                                         "filtered overlaps and made a project-specific 90/10 split.",
                              "counts": dict(counts)}
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["counts"] = {
        name: {"accepted": len(rows),
               "answer_tokens": sum(len(row["tokens"]) - row["answer"] for row in rows)}
        for name, rows in (("train", train), ("valid", valid))
    }
    manifest["ready_for_training"] = counts["train_added"] > 0 and counts["valid_added"] > 0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest["ready_for_training"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "mbpp", "benchmark", "model-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.exit(0 if build(args.base, args.mbpp, args.benchmark, args.model_dir, args.out) else 2)
