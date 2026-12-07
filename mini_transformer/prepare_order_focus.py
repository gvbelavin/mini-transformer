"""Emphasize the first diverging answer tokens in the two operation assignments."""

import argparse
from collections import defaultdict
from itertools import takewhile
import json
from pathlib import Path
import shutil

from data import file_hash, load_prepared, write_jsonl


MULTIPLIER = 8
SPAN = 3


def priorities(tokenizer, pair):
    programs = [row["code"].splitlines(keepends=True) for row in pair]
    answer_ids = [row["tokens"][row["answer"]:-1] for row in pair]
    offsets = [[], []]
    for line_index in (1, 2):
        steps = [tokenizer.encode(program[line_index].rstrip("\n")) for program in programs]
        common = sum(1 for _ in takewhile(lambda values: values[0] == values[1], zip(*steps)))
        for i, program in enumerate(programs):
            start = len(tokenizer.encode("".join(program[:line_index])))
            step = steps[i]
            if common >= len(step) or answer_ids[i][start:start + len(step)] != step:
                raise ValueError(f"Не удалось выровнять токены шага {line_index}")
            offsets[i].extend(range(start + common, start + min(common + SPAN, len(step))))
    return offsets


def prepare(base, out):
    tokenizer, train, _, manifest = load_prepared(base)
    if (file_hash(base / "test.jsonl") != manifest["pipelines"]["test_sha256"]
            or file_hash(base / "paired-test.jsonl") != manifest["ordering"]["paired_test_sha256"]):
        raise ValueError("Отложенные задачи изменились")
    pairs = defaultdict(list)
    for row in train:
        if row.get("source") == "order":
            pairs[row["pair"]].append(row)
    for pair in pairs.values():
        if (len(pair) != 2 or pair[0]["pipeline"][0] == pair[1]["pipeline"][0]
                or pair[0]["pipeline"][1:] != pair[1]["pipeline"][1:]):
            raise ValueError("Ожидаются два порядка одних и тех же операций")
        for row, offsets in zip(pair, priorities(tokenizer, pair)):
            row["priority_tokens"] = offsets
            row["priority_token_weight"] = MULTIPLIER
    weighted = [row for row in train if row.get("priority_tokens")]
    if len(weighted) != manifest["ordering"]["added_training_tasks"] or not weighted:
        raise ValueError("Не все парные примеры получили веса")
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    for name in ("tokenizer.json", "valid.jsonl", "test.jsonl", "paired-test.jsonl"):
        shutil.copyfile(base / name, out / name)
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["order_focus"] = {
        "pairs": len(pairs), "weighted_examples": len(weighted), "token_weight": MULTIPLIER,
        "max_selected_tokens_per_assignment": SPAN,
        "weighted_tokens": sum(len(row["priority_tokens"]) for row in weighted),
        "training_pairs": len(train),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["order_focus"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.out)
