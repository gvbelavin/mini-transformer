"""Blend more Python code with the existing Russian instruction corpus."""

import argparse
import ast
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import textwrap
import warnings

from data import FENCE, ast_key, digest, file_hash, jsonl, load_prepared, write_jsonl
from prepare_magicoder import REVISION, SOURCE, benchmark_keys, function_parts


FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
STRUCTURES = (*FUNCTIONS, ast.ClassDef, ast.For, ast.While, ast.If, ast.Try, ast.With)


def answer_tokens(row):
    return len(row["tokens"]) - row["answer"]


def code_keys(tree):
    signatures = [function_parts(deepcopy(node))[:2]
                  for node in ast.walk(tree) if isinstance(node, FUNCTIONS)]
    return ast_key(tree), signatures


def prepare(base, previous, original, source, benchmark, out):
    tokenizer, train, valid, manifest = load_prepared(base)
    _, _, previous_valid, previous_manifest = load_prepared(previous)
    _, _, original_valid, _ = load_prepared(original)
    base_test = base / "test.jsonl"
    previous_test = previous / "test.jsonl"
    if (file_hash(base_test) != manifest["generalization"]["test_sha256"]
            or file_hash(previous_test) != previous_manifest["generalization"]["test_sha256"]):
        raise ValueError("Отложенные тестовые выборки изменились")
    if file_hash(benchmark) != manifest["benchmark_sha256"]:
        raise ValueError("HumanEval-ru не соответствует манифесту")
    holdout = valid + previous_valid + original_valid + list(jsonl(base_test)) + list(jsonl(previous_test))
    protected_ids = {row["id"] for row in holdout if row["id"].startswith("magicoder-")}
    _, benchmark_names, benchmark_functions = benchmark_keys(benchmark)
    heldout_functions = set(benchmark_functions)
    modules = set()
    for row in train + holdout:
        module, _ = code_keys(ast.parse(row["code"]))
        modules.add(module)
    for row in holdout:
        _, functions = code_keys(ast.parse(row["code"]))
        heldout_functions.update(fingerprint for _, fingerprint in functions)

    counts = Counter()
    candidates = []
    for raw in jsonl(source):
        if raw.get("lang") != "python":
            continue
        counts["python_source_rows"] += 1
        key = f"magicoder-{raw['raw_index']}-{raw['index']}"
        if key in protected_ids:
            counts["heldout_source_ids"] += 1
            continue
        reply = raw["solution"].strip()
        blocks = FENCE.findall(reply)
        for i, block in enumerate(blocks or (reply,)):
            code = textwrap.dedent(block).strip("\n") + "\n"
            if not 30 <= len(code) <= 3600:
                counts["character_limits"] += 1
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", SyntaxWarning)
                    tree = ast.parse(code)
                    compile(tree, "<training corpus>", "exec")
            except (SyntaxError, SyntaxWarning, ValueError):
                counts["syntax"] += 1
                continue
            if not any(isinstance(node, STRUCTURES) for node in tree.body):
                counts["no_structure"] += 1
                continue
            module, functions = code_keys(tree)
            if module in modules:
                counts["duplicate_module"] += 1
                continue
            if any(name in benchmark_names or fingerprint in heldout_functions
                   for name, fingerprint in functions):
                counts["heldout_code"] += 1
                continue
            prompt = "Код на Python."
            tokens = tokenizer.example(prompt, code)
            if len(tokens["tokens"]) > 513:
                counts["context"] += 1
                continue
            modules.add(module)
            row = {"id": f"python-program-{key}-{i}", "source": "magicoder_code",
                   "signature": None, "prompt": prompt, "code": code, **tokens}
            candidates.append(row)

    base_tokens = sum(map(answer_tokens, train))
    budget = 2 * base_tokens
    added, added_tokens = [], 0
    candidates.sort(key=lambda row: digest(row["id"]))
    for row in candidates:
        size = answer_tokens(row)
        if size <= budget - added_tokens:
            added.append(row)
            added_tokens += size
    if not added:
        raise ValueError("В корпусе не найдено дополнительных программ Python")
    functional_valid = valid + previous_valid
    if len({row["id"] for row in functional_valid}) != len(functional_valid):
        raise ValueError("В валидационной выборке есть дубликаты")
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train + added)
    write_jsonl(out / "valid.jsonl", functional_valid)
    shutil.copyfile(base / "tokenizer.json", out / "tokenizer.json")
    shutil.copyfile(base_test, out / "test.jsonl")
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["counts"] = {"train": {"accepted": len(train) + len(added)},
                          "valid": {"accepted": len(functional_valid)},
                          "test": {"accepted": manifest["counts"]["test"]["accepted"]}}
    manifest["global_training"] = {
        "instruction_pairs": len(train), "code_examples": len(added),
        "instruction_answer_tokens": base_tokens, "code_answer_tokens": added_tokens,
        "screened_candidates": len(candidates), "screen_counts": dict(counts),
        "code_source": SOURCE, "source_revision": REVISION, "license": "MIT",
        "source_sha256": file_hash(source),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({**manifest["counts"], **manifest["global_training"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "previous", "original", "source", "benchmark", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.previous, args.original, args.source, args.benchmark, args.out)
