"""Prepare instruction-only examples with held-out combinations of Python operations."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import shutil

from data import digest, file_hash, jsonl, load_prepared, normalize, write_jsonl
from functional import grade


FILTERS = {
    "positive": ("оставь только строго положительные числа", "n > 0"),
    "even": ("оставь только чётные числа", "n % 2 == 0"),
    "odd": ("оставь только нечётные числа", "n % 2 != 0"),
    "greater": ("оставь только числа строго больше {threshold}", "n > {threshold}"),
    "at_most": ("оставь только числа не больше {threshold}", "n <= {threshold}"),
}
MAPS = {
    "square": ("возведи каждый элемент в квадрат", "n * n"),
    "absolute": ("замени каждый элемент его модулем", "abs(n)"),
    "negate": ("поменяй знак каждого элемента", "-n"),
    "add": ("прибавь {amount} к каждому элементу", "n + {amount}"),
    "multiply": ("умножь каждый элемент на {amount}", "n * {amount}"),
}
REDUCERS = {
    "sum": ("верни сумму полученных чисел", "sum(values)"),
    "length": ("верни количество элементов результата", "len(values)"),
    "maximum": ("верни максимум, а для пустого результата верни 0", "max(values) if values else 0"),
    "minimum": ("верни минимум, а для пустого результата верни 0", "min(values) if values else 0"),
    "list": ("верни список в полученном порядке", "values"),
}
TRAIN_FORMS = (
    "На вход поступает список целых чисел. Сначала {first}, затем {second}, а в конце {result}.",
    "Напиши функцию для списка целых. Шаг 1: {first}. Шаг 2: {second}. Шаг 3: {result}.",
    "Для входного списка целых чисел выполни по очереди: {first}; {second}; {result}.",
    "Функция получает список целых чисел. {first}, потом {second} и {result}.",
    "Возьми список целых. Прежде всего {first}. После этого {second}. В конце {result}.",
    "Нужна функция над списком целых чисел: сперва {first}, после чего {second}, затем {result}.",
)
TEST_FORMS = (
    "Задача на порядок действий со списком целых: сначала {first}. "
    "Затем для результата первого шага {second}. В завершение {result}.",
    "Запиши на Python три последовательных шага для списка целых чисел: "
    "(а) {first}, (б) {second}, (в) {result}.",
)
NAMES = ("process_numbers", "transform_numbers", "calculate_result")


def describe(combo, threshold, amount, *, filters=FILTERS, maps=MAPS):
    order, filt, mapper, reducer = combo
    fields = {"threshold": threshold, "amount": amount}
    filtered, predicate = (value.format(**fields) for value in filters[filt])
    mapped, expression = (value.format(**fields) for value in maps[mapper])
    result, output = REDUCERS[reducer]
    operations = ((filtered, f"[n for n in {{source}} if {predicate}]"),
                  (mapped, f"[{expression} for n in {{source}}]"))
    if order == "map_first":
        operations = operations[::-1]
    (first, step1), (second, step2) = operations
    body = (f"    intermediate = {step1.format(source='numbers')}\n"
            f"    values = {step2.format(source='intermediate')}\n"
            f"    return {output}\n")
    return first, second, result, body


def test_inputs(threshold, amount):
    return [
        [], [0], [1], [-1], [threshold], [threshold + 1], [threshold - 1],
        [-amount, 0, amount, 2 * amount, -2 * amount, 1, -1],
        [threshold + 2, threshold - 2, threshold + 1, threshold, threshold - 1,
         -threshold - 1, -threshold, -threshold + 1, threshold + 2],
        [10, -5, 0, -4, 3, 10, 4, -1, 21, -22],
        list(range(-20, 21)), list(range(29, -30, -2)),
    ]


def reference(body, name):
    code = f"def {name}(numbers):\n{body}"
    namespace = {}
    exec(compile(code, "<trusted pipeline reference>", "exec"), namespace)
    return code, namespace[name]


def different_order(triple):
    _, _, _, a = describe(("filter_first", *triple), 5, 3)
    _, _, _, b = describe(("map_first", *triple), 5, 3)
    _, left = reference(a, NAMES[0])
    _, right = reference(b, NAMES[0])
    return any(left(values) != right(values) for values in test_inputs(5, 3))


def prepare(base, legacy, out):
    tokenizer, original, _, manifest = load_prepared(base)
    prior = list(jsonl(legacy / "valid.jsonl"))
    if len(prior) != 92 or not all(grade(row["code"], row) for row in prior):
        raise ValueError("Исходная валидационная выборка не прошла проверку")
    old_test = base / "test.jsonl"
    if file_hash(old_test) != manifest["generalization"]["test_sha256"]:
        raise ValueError("Хеш исходной отложенной выборки изменился")

    triples = list(product(FILTERS, MAPS, REDUCERS))
    rng = random.Random(463)
    eligible = [triple for triple in triples if triple[2] != "length" and different_order(triple)]
    rng.shuffle(eligible)
    split_triples = {"validation": set(eligible[:12]), "test": set(eligible[12:30])}
    order_probes = {("map_first", *triple) for triple in eligible[30:44]}
    train, valid, test = [], [], []
    seen = {normalize(row["prompt"]) for row in original + prior + list(jsonl(old_test))}
    for triple in triples:
        for order in ("filter_first", "map_first"):
            combo = (order, *triple)
            if triple in split_triples["validation"]:
                split, category = valid, "held_out_combination"
            elif triple in split_triples["test"]:
                split, category = test, "held_out_combination"
            elif combo in order_probes:
                split, category = test, "held_out_order"
            else:
                split, category = train, "training"
            training = split is train
            variants = list(product(TRAIN_FORMS, NAMES)) if training else [(TEST_FORMS[0], NAMES[0])]
            for i, (form, name) in enumerate(variants):
                if category == "held_out_order":
                    threshold, amount = 5, 3
                else:
                    threshold = rng.randint(-7, 23)
                    amount = rng.choice((2, 3, 4, 5, 6, 8, 11))
                first, second, result, body = describe(combo, threshold, amount)
                if not training:
                    form = TEST_FORMS[int(order == "map_first")]
                prompt = form.format(first=first, second=second, result=result)
                signature = f"{name}(numbers)"
                if training and i % 4:
                    prompt += f" Имя функции — {name}."
                if training and i % 3 == 0:
                    signature = None
                key = normalize(prompt)
                if key in seen:
                    if training:
                        continue
                    raise ValueError(f"Дубликат отложенной задачи: {combo}")
                seen.add(key)
                code, target = reference(body, name)
                row = {"id": "pipeline-" + digest(prompt)[:18], "source": "pipeline",
                       "pipeline": list(combo), "category": category, "prompt": prompt,
                       "signature": signature, "code": code, **tokenizer.example(prompt, code, signature)}
                if not training:
                    row["cases"] = [{"args": [values], "expected": target(values)}
                                    for values in test_inputs(threshold, amount)]
                    row["validation_group"] = "pipelines"
                    if not grade(code, row):
                        raise ValueError(f"Проверяющий интерпретатор не согласен с Python: {combo}")
                split.append(row)

    train_combinations = {tuple(row["pipeline"]) for row in train}
    for row in valid + test:
        order, *triple = row["pipeline"]
        if (order, *triple) in train_combinations:
            raise ValueError("Отложенное сочетание попало в обучение")
        reverse = "map_first" if order == "filter_first" else "filter_first"
        if ((reverse, *triple) in train_combinations) != (row["category"] == "held_out_order"):
            raise ValueError("Не удалось изолировать проверяемый порядок операций")
    valid = [{**row, "validation_group": "previous"} for row in prior] + valid
    if any(len(row["tokens"]) > 513 for row in train + valid + test):
        raise ValueError("Пример превышает контекст модели")

    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base / "tokenizer.json", out / "tokenizer.json")
    write_jsonl(out / "train.jsonl", original + train)
    write_jsonl(out / "valid.jsonl", valid)
    write_jsonl(out / "test.jsonl", test)
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["counts"] = {"train": {"accepted": len(original) + len(train)},
                          "valid": {"accepted": len(valid)}, "test": {"accepted": len(test)}}
    manifest["pipelines"] = {"added_pairs": len(train), "validation_combinations": len(valid) - len(prior),
                             "training_combinations": len(train_combinations),
                             "previous_validation": len(prior), "previous_test_sha256": file_hash(old_test),
                             "test_sha256": file_hash(out / "test.jsonl")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({**manifest["counts"], **manifest["pipelines"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "legacy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.legacy, args.out)
