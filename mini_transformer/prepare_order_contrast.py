"""Mark the first answer decision where opposite operation orders disagree."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from data import file_hash, load_prepared, write_jsonl
from trainer import ORDER_CONTRAST_SCALE


def prepare(base, out):
    _, train, _, manifest = load_prepared(base)
    heldout = (("test.jsonl", "pipelines", "test_sha256"),
               ("paired-test.jsonl", "ordering", "paired_test_sha256"),
               ("diverse-paired-test.jsonl", "diverse_order", "fresh_test_sha256"))
    if any(file_hash(base / file) != manifest[section][key]
           for file, section, key in heldout):
        raise ValueError("Отложенные задачи изменились")
    pairs = defaultdict(list)
    for row in train:
        if row.get("source") in {"order", "order_diverse"}:
            pairs[row["pair"]].append(row)
    for pair in pairs.values():
        if (len(pair) != 2 or pair[0]["pipeline"][0] == pair[1]["pipeline"][0]
                or pair[0]["pipeline"][1:] != pair[1]["pipeline"][1:]):
            raise ValueError("Ожидаются два порядка одних и тех же операций")
        a, b = [row["tokens"][row["answer"]:-1] for row in pair]
        mismatch = next((i for i, (left, right) in enumerate(zip(a, b)) if left != right), None)
        if mismatch is None:
            raise ValueError("У двух эталонных ответов нет различающего токена")
        pair[0]["order_contrast"] = [mismatch, b[mismatch]]
        pair[1]["order_contrast"] = [mismatch, a[mismatch]]
    expected = manifest["ordering"]["added_training_pairs"] + manifest["diverse_order"]["added_training_pairs"]
    if len(pairs) != expected or not pairs:
        raise ValueError("Парные примеры не совпадают с манифестом")
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    for name in ("tokenizer.json", "valid.jsonl", *(row[0] for row in heldout)):
        shutil.copyfile(base / name, out / name)
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["order_contrast"] = {"training_pairs": len(pairs), "weighted_examples": 2 * len(pairs),
                                  "penalty_scale": ORDER_CONTRAST_SCALE}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["order_contrast"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.out)
