"""Extend the operation vocabulary and reserve new matched test pairs."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import shutil

from data import file_hash, jsonl, load_prepared, normalize, write_jsonl
from prepare_order import paired_rows
from prepare_pipelines import FILTERS, MAPS, NAMES, REDUCERS, describe, test_inputs


MORE_FILTERS = {
    "negative": ("оставь только строго отрицательные числа", "n < 0"),
    "divisible": ("оставь числа, делящиеся на {threshold} без остатка", "n % {threshold} == 0"),
    "bounded": ("оставь числа в диапазоне от −{threshold} до {threshold} включительно",
                "-{threshold} <= n <= {threshold}"),
    "not_divisible": ("оставь числа, которые не делятся на {threshold} без остатка",
                       "n % {threshold} != 0"),
}
MORE_MAPS = {
    "subtract": ("вычти {amount} из каждого числа", "n - {amount}"),
    "remainder": ("замени каждое число остатком от его деления на {amount}", "n % {amount}"),
    "clip_zero": ("замени отрицательные числа нулём, остальные оставь как есть", "max(0, n)"),
    "absolute_plus": ("замени каждое число его модулем плюс {amount}", "abs(n) + {amount}"),
}
ALL_FILTERS = {**FILTERS, **MORE_FILTERS}
ALL_MAPS = {**MAPS, **MORE_MAPS}

TRAIN_FORMS = (
    "Получив список целых чисел, сначала {first}. После этого для полученного списка {second}. "
    "Когда закончишь оба шага, {result}.",
    "Обработай список чисел двумя шагами. Первый: {first}. Второй: {second}, взяв результат "
    "первого. В качестве ответа {result}.",
    "Функция обрабатывает список целых. Из исходных данных {first}. Далее {second}, используя "
    "полученный список. В итоге {result}.",
    "Выполни последовательно три действия над списком: {first}, потом {second}, затем {result}.",
    "Список целых проходит через два этапа. На первом {first}, на втором {second} для элементов "
    "после первого этапа. После этого {result}.",
    "Дан список целых. Сперва {first}. Следом {second} для того, что осталось после первого "
    "шага. В конце {result}.",
    "Используй список чисел в таком порядке: (1) {first}, (2) {second} на результате шага 1, "
    "(3) {result}.",
    "Напиши обработку списка целых. Начни с действия «{first}». Следующий шаг — «{second}» "
    "над выходом первого. В завершение {result}.",
)
VALID_FORM = ("Из списка целых чисел нужно получить результат за три шага. Для исходного списка "
              "{first}. Для списка после этого действия {second}. Заключительный шаг: {result}.")
TEST_FORMS = (
    "Напиши функцию для списка целых. Важна последовательность: сперва {first}, после этого "
    "{second} для полученного списка. Когда оба действия выполнены, {result}.",
    "Передай результат каждого шага в следующий. Данные — список целых чисел. Шаг А: {first}. "
    "Шаг Б: {second}. После шага Б {result}.",
)


def describe_more(combo, threshold, amount):
    return describe(combo, threshold, amount, filters=ALL_FILTERS, maps=ALL_MAPS)


def diverse_inputs(threshold, amount):
    rng = random.Random(300 + threshold * 31 + amount)
    return (test_inputs(threshold, amount)
            + [[0, 0, 0], [threshold * 3, -threshold * 3, threshold * 3 + 1, -threshold * 3 - 1],
               [rng.randint(-35, 40) for _ in range(13)],
               [rng.randint(-100, 100) for _ in range(19)]])


def prepare(base, out):
    tokenizer, source, valid, manifest = load_prepared(base)
    for name, key, field in (("test.jsonl", "pipelines", "test_sha256"),
                             ("paired-test.jsonl", "ordering", "paired_test_sha256")):
        if file_hash(base / name) != manifest[key][field]:
            raise ValueError(f"Изменилась отложенная выборка {name}")
    prior_test = list(jsonl(base / "test.jsonl")) + list(jsonl(base / "paired-test.jsonl"))
    seen = {normalize(row["prompt"]) for row in source + valid + prior_test}
    old_combinations = {tuple(row["pipeline"][1:]) for row in source if "pipeline" in row}
    rng = random.Random(184)

    def make(triple, threshold, amount, form, name, category, *, tests):
        return paired_rows(tokenizer, triple, threshold, amount, form, name, category, tests=tests,
                           render=describe_more, inputs_for=diverse_inputs, source="order_diverse")

    eligible = []
    for triple in product(ALL_FILTERS, ALL_MAPS, REDUCERS):
        filt, mapper, reducer = triple
        if (triple in old_combinations or (filt not in MORE_FILTERS and mapper not in MORE_MAPS)
                or reducer == "length"):
            continue
        if make(triple, 5, 3, TRAIN_FORMS[0], NAMES[0], "training", tests=False):
            eligible.append(triple)
    rng.shuffle(eligible)
    if len(eligible) < 116:
        raise ValueError("Недостаточно различимых сочетаний для разбиения")
    val_triples, test_triples, train_triples = eligible[:12], eligible[12:36], eligible[36:146]
    added_train, added_valid, fresh_test = [], [], []

    def add(rows, split, required=False):
        keys = [normalize(row["prompt"]) for row in rows]
        if len(set(keys)) != 2 or any(key in seen for key in keys):
            if required:
                raise ValueError("Не удалось собрать уникальную отложенную пару")
            return
        seen.update(keys)
        split.extend(rows)

    for triple in train_triples:
        for i, form in enumerate(TRAIN_FORMS):
            threshold, amount = (5, 3) if i == 0 else (
                rng.choice((2, 3, 5, 7, 9, 11)), rng.choice((2, 3, 4, 6, 8, 11)))
            add(make(triple, threshold, amount, form, NAMES[i % len(NAMES)], "training", tests=False),
                added_train)
    for triple in val_triples:
        add(make(triple, 5, 3, VALID_FORM, NAMES[0], "diverse_pair_validation", tests=True),
            added_valid, required=True)
    for i, triple in enumerate(test_triples):
        add(make(triple, 5, 3, TEST_FORMS[i % len(TEST_FORMS)], NAMES[0], "diverse_pair_test", tests=True),
            fresh_test, required=True)
    learned = old_combinations | {tuple(row["pipeline"][1:]) for row in added_train}
    if learned & (set(val_triples) | set(test_triples)):
        raise ValueError("Отложенное сочетание попало в обучение")
    if any(len(row["tokens"]) > 513 for row in added_train + added_valid + fresh_test):
        raise ValueError("Пример превышает контекст модели")

    # This experiment changes the corpus, with ordinary token loss on all replies.
    for row in source:
        row.pop("priority_tokens", None)
        row.pop("priority_token_weight", None)
    train, combined_valid = source + added_train, valid + added_valid
    out.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "test.jsonl", "paired-test.jsonl"):
        shutil.copyfile(base / name, out / name)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "valid.jsonl", combined_valid)
    write_jsonl(out / "diverse-paired-test.jsonl", fresh_test)
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest.pop("order_focus", None)
    manifest["counts"]["train"] = {"accepted": len(train)}
    manifest["counts"]["valid"] = {"accepted": len(combined_valid)}
    manifest["diverse_order"] = {
        "new_filters": list(MORE_FILTERS), "new_transforms": list(MORE_MAPS),
        "added_training_pairs": len(added_train) // 2, "added_training_tasks": len(added_train),
        "training_combinations": len({tuple(row["pipeline"][1:]) for row in added_train}),
        "fresh_validation_pairs": len(added_valid) // 2, "fresh_test_pairs": len(fresh_test) // 2,
        "fresh_test_sha256": file_hash(out / "diverse-paired-test.jsonl"),
        "token_weighting": "uniform",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({**manifest["counts"], **manifest["diverse_order"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.out)
