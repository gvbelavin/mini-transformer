"""Pair opposite operation orders while holding out complete pipelines."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import shutil

from data import digest, file_hash, jsonl, load_prepared, normalize, write_jsonl
from functional import grade
from prepare_pipelines import NAMES, describe, reference, test_inputs


ORDERS = ("filter_first", "map_first")
TRAIN_FORMS = (
    "Для списка целых чисел сначала {first}. Для полученного списка {second}. В конце {result}.",
    "Нужна функция над списком целых. Шаг 1: {first}. Шаг 2 над результатом первого: {second}. Шаг 3: {result}.",
    "Выполни последовательно. Сначала {first}. После этого над оставшимися или изменёнными числами {second}. Затем {result}.",
    "Обработай список по порядку. На исходных числах {first}. На результате {second}. В завершение {result}.",
    "На входе список целых чисел. Прежде всего {first}. Затем для полученного списка {second}. После обоих действий {result}.",
    "Напиши функцию с двумя шагами над списком. Первый шаг: {first}. Второй шаг обрабатывает выход первого: {second}. Потом {result}.",
    "Для списка целых выполни инструкции в данном порядке. Вначале {first}. После первого шага {second}. По итогам {result}.",
)
VALID_FORM = ("Обработай входные целые числа в указанной последовательности. "
              "На первом этапе {first}. Возьми результат этого этапа и {second}. Наконец {result}.")
TEST_FORM = ("Нужна функция, которая передаёт результат одного действия в следующее. "
             "Вход — список целых. Сначала {first}. Затем {second}. По окончании {result}.")


def paired_rows(tokenizer, triple, threshold, amount, form, name, group, *,
                tests, render=describe, inputs_for=test_inputs, source="order"):
    pair = "order-pair-" + digest(repr((triple, threshold, amount, form, name)))[:18]
    inputs = inputs_for(threshold, amount)
    rows, expected = [], []
    for order in ORDERS:
        combo = (order, *triple)
        first, second, result, body = render(combo, threshold, amount)
        prompt = form.format(first=first, second=second, result=result)
        if not tests:
            prompt += f" Имя функции — {name}."
        code, gold = reference(body, name)
        values = [gold(numbers) for numbers in inputs]
        expected.append(values)
        signature = f"{name}(numbers)"
        row = {"id": "order-" + digest(prompt)[:18], "source": source, "pair": pair,
               "pipeline": list(combo), "category": group, "prompt": prompt,
               "signature": signature, "code": code, **tokenizer.example(prompt, code, signature)}
        if tests:
            row["validation_group"] = group
            row["cases"] = [{"args": [numbers], "expected": answer}
                            for numbers, answer in zip(inputs, values)]
            if not grade(code, row):
                raise ValueError(f"Эталон не прошёл тесты: {combo}")
        rows.append(row)
    if expected[0] == expected[1]:
        return []
    if tests and (grade(rows[0]["code"], rows[1]) or grade(rows[1]["code"], rows[0])):
        raise ValueError("Тесты должны отвергать реализацию с обратным порядком")
    return rows


def prepare(base, out):
    tokenizer, original, original_valid, manifest = load_prepared(base)
    test_path = base / "test.jsonl"
    if file_hash(test_path) != manifest["pipelines"]["test_sha256"]:
        raise ValueError("Проверочные задачи изменились")
    original_test = list(jsonl(test_path))
    available = {tuple(row["pipeline"]) for row in original if row["source"] == "pipeline"}
    train_triples = sorted(combo[1:] for combo in available
                           if combo[0] == ORDERS[0] and (ORDERS[1], *combo[1:]) in available)
    validation_triples = sorted({tuple(row["pipeline"][1:]) for row in original_valid
                                 if row["validation_group"] == "pipelines"})
    test_triples = sorted({tuple(row["pipeline"][1:]) for row in original_test
                           if row["category"] == "held_out_combination"})
    if set(train_triples) & (set(validation_triples) | set(test_triples)):
        raise ValueError("Отложенное сочетание попало в обучение")
    rng = random.Random(971)
    seen = {normalize(row["prompt"]) for row in original + original_valid + original_test}

    def add(rows, split, *, require):
        keys = [normalize(row["prompt"]) for row in rows]
        if not rows or len(set(keys)) != len(keys) or any(key in seen for key in keys):
            if require:
                raise ValueError("Не удалось собрать различимую отложенную пару")
            return
        seen.update(keys)
        split.extend(rows)

    added, validation, paired_test = [], [], []
    for triple in train_triples:
        for form, name in product(TRAIN_FORMS, NAMES):
            threshold = rng.randint(-7, 23)
            amount = rng.choice((2, 3, 4, 5, 6, 8, 11))
            rows = paired_rows(tokenizer, triple, threshold, amount, form, name, "training", tests=False)
            add(rows, added, require=False)
    for triples, form, split, group in ((validation_triples, VALID_FORM, validation, "order_pairs"),
                                        (test_triples, TEST_FORM, paired_test, "order_pairs_test")):
        for triple in triples:
            rows = paired_rows(tokenizer, triple, 5, 3, form, NAMES[0], group, tests=True)
            add(rows, split, require=True)
    if any(len(row["tokens"]) > 513 for row in added + validation + paired_test):
        raise ValueError("Пример превышает контекст модели")

    train, valid = original + added, original_valid + validation
    out.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "test.jsonl"):
        shutil.copyfile(base / name, out / name)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "valid.jsonl", valid)
    write_jsonl(out / "paired-test.jsonl", paired_test)
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["counts"] = {"train": {"accepted": len(train)}, "valid": {"accepted": len(valid)},
                          "test": {"accepted": len(original_test)}}
    manifest["ordering"] = {
        "added_training_tasks": len(added), "added_training_pairs": len(added) // 2,
        "paired_validation_count": len(validation) // 2, "paired_test_count": len(paired_test) // 2,
        "paired_test_sha256": file_hash(out / "paired-test.jsonl"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({**manifest["counts"], **manifest["ordering"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.out)
