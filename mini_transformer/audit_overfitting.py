"""Audit transfer from training prompts to held-out and hand-written tasks."""

import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import chain
import json
from pathlib import Path

from compare_practice import generations, parsed_function
from data import file_hash, jsonl, load_prepared, normalize
from functional import Interpreter, Returned, Unsupported, function_from, grade
from trainer import cuda_device, restore, validation_loss


NUMBER_LISTS = (
    [], [0], [1], [-1], [3], [-3], [5], [6], [-5],
    [6, 2, 5, 1, 0, -1, -3, -5, 6, 12], list(range(-13, 14)),
    [23, -11, 0, -22, 8, 7, 18, 19, -6, -7, 12],
)
WORD_LISTS = (
    [], [""], ["a"], [" a"], [" A", "  ", "apple ", " a dog", "z", "ana"],
    ["\ta", "apple ", "a  ", "aardvark", "apricot", " A", "z a"], ["cat", "dog ", "boat", " "],
)
TEXTS = ("", "A", "A a", "AAaaaaA", "abBA", "Aрбуз", "ABCabC", " mir  ", "топот")


# These prompts and answers are written independently of the training generators.
STANDALONE = (
    ("n", "is_even(n)", "Нужна проверка для целых, в том числе отрицательных. "
     "Пусть функция вернёт True, если число можно разбить на пары без остатка.", "return n % 2 == 0",
     tuple(range(-10, 11))),
    ("items", None, "Из очереди нужны максимум три последних элемента. Верни их в том порядке, "
     "в котором они стояли. Если очередь короче, верни всё, что в ней было.", "return items[-3:]",
     NUMBER_LISTS),
    ("s", None, "При чтении слева направо и справа налево строка должна быть одной и той же. "
     "Проверь это, сохраняя различие между регистром и учитывая пробелы.", "return s == s[::-1]",
     (*TEXTS, "Aba", " а ", "aa", "ab a")),
    ("numbers", "sum_even_numbers(numbers)", "В отчёт попадают лишь чётные значения. Верни общую "
     "сумму этих значений. Отрицательные чётные числа тоже входят в сумму.",
     "return sum(n for n in numbers if n % 2 == 0)", NUMBER_LISTS),
    ("n", "clamp_percent(n)", "В интерфейсе процент должен лежать от 0 до 100. Значения за "
     "пределами диапазона замени ближайшей границей и верни результат.", "return min(100, max(0, n))",
     (-300, -1, 0, 1, 37, 99, 100, 101, 580)),
    ("numbers", None, "В ряду измерений нули означают пропуски. Посчитай среднее всех остальных "
     "значений, включая отрицательные. Когда измерений нет, верни 0.",
     "values = [n for n in numbers if n != 0]\nreturn sum(values) / len(values) if values else 0",
     (*NUMBER_LISTS, [0, 0], [0, 0, 5], [-2, 0, 1])),
    ("words", None, "Верни список полей, убрав пустые строки и строки из одних пробельных "
     "символов. Остальным строкам оставь исходные пробелы и порядок.",
     "return [word for word in words if word.strip()]", WORD_LISTS),
    ("numbers", "mask_negative(numbers)", "Верни копию показаний, заменив каждый минусовой "
     "элемент на ноль. Сохрани исходный порядок и длину.", "return [max(0, n) for n in numbers]",
     NUMBER_LISTS),
)

PAIRS = (
    ("numbers", "process_numbers(numbers)", NUMBER_LISTS,
     "С каждого остатка сначала спиши три единицы. В сумму включи остатки, которые после списания "
     "остались неотрицательными.",
     "values = [n - 3 for n in numbers]\nreturn sum(n for n in values if n >= 0)",
     "Сначала возьми только исходные неотрицательные остатки. С каждого из них спиши три единицы "
     "и сложи результаты. Отрицательные результаты списания оставь в сумме.",
     "values = [n for n in numbers if n >= 0]\nreturn sum(n - 3 for n in values)"),
    ("numbers", "process_numbers(numbers)", NUMBER_LISTS,
     "Ко всем показаниям сначала добавь 2. Для итогового списка возьми те исправленные показания, "
     "которые строго больше 5.",
     "values = [n + 2 for n in numbers]\nreturn [n for n in values if n > 5]",
     "Отбери показания, которые были строго больше 5 до исправления. Прибавь 2 к каждому "
     "отобранному показанию и верни список.",
     "values = [n for n in numbers if n > 5]\nreturn [n + 2 for n in values]"),
    ("numbers", "process_numbers(numbers)", NUMBER_LISTS,
     "Оставь отрицательные показания, переведи их в модули и верни самый большой модуль. Если "
     "подходящих показаний нет, ответ 0.",
     "values = [abs(n) for n in numbers if n < 0]\nreturn max(values) if values else 0",
     "Сначала переведи все показания в модули. Среди результатов оставь строго отрицательные "
     "и верни наибольший из них, а если подходящих значений нет, верни 0.",
     "values = [n for n in [abs(x) for x in numbers] if n < 0]\nreturn max(values) if values else 0"),
    ("numbers", "process_numbers(numbers)", NUMBER_LISTS,
     "У каждого числа возьми остаток от деления на 5 по правилам Python. Посчитай, сколько "
     "получилось строго положительных остатков.",
     "values = [n % 5 for n in numbers]\nreturn sum(1 for n in values if n > 0)",
     "Удали исходные числа, которые не больше нуля. Для каждого оставшегося числа вычисли "
     "остаток от деления на 5. Посчитай все полученные остатки, включая нулевые.",
     "values = [n % 5 for n in numbers if n > 0]\nreturn len(values)"),
    ("numbers", "process_numbers(numbers)", NUMBER_LISTS,
     "Сначала исправь отрицательные значения на ноль. Из исправленного ряда выкинь числа, "
     "которые делятся на 3 без остатка, и верни оставшиеся.",
     "values = [max(0, n) for n in numbers]\nreturn [n for n in values if n % 3 != 0]",
     "Сначала выкинь из исходного ряда числа, которые делятся на 3 без остатка. Затем исправь "
     "отрицательные значения на ноль и верни весь результат.",
     "values = [n for n in numbers if n % 3 != 0]\nreturn [max(0, n) for n in values]"),
    ("numbers", "process_numbers(numbers)", NUMBER_LISTS,
     "Разверни весь список, а из развёрнутого возьми максимум три первых элемента.",
     "return numbers[::-1][:3]",
     "Возьми максимум три первых элемента исходного списка. Разверни порядок только у "
     "выбранных элементов.", "return numbers[:3][::-1]"),
    ("words", "process_words(words)", WORD_LISTS,
     "У всех строк сначала обрежь пробельные символы по краям. Верни только те очищенные "
     "строки, которые начинаются со строчной латинской буквы a.",
     "values = [word.strip() for word in words]\nreturn [word for word in values if word.startswith('a')]",
     "Возьми строки, которые уже начинаются со строчной латинской буквы a до какой-либо "
     "очистки. Только у выбранных строк обрежь пробельные символы по краям.",
     "values = [word for word in words if word.startswith('a')]\nreturn [word.strip() for word in values]"),
    ("s", "process_text(s)", TEXTS,
     "В строке сначала переведи все буквы в нижний регистр. Потом замени заглавные латинские "
     "A символом x. Верни преобразованную строку.",
     "return s.lower().replace('A', 'x')",
     "В исходной строке замени заглавные латинские A символом x. Затем переведи результат "
     "в нижний регистр и верни его.", "return s.replace('A', 'x').lower()"),
)


def oracle(code, metadata, args):
    fn = function_from(code, metadata)
    names = [arg.arg for arg in fn.args.args]
    env = dict(zip(names, deepcopy(args), strict=True))
    try:
        Interpreter().statements(fn.body, env)
    except Returned as output:
        return output.value
    return None


def hand_rows(tokenizer):
    def row(identifier, group, arg, signature, prompt, body, examples, pair=None):
        name = signature.split("(", maxsplit=1)[0] if signature else "solve"
        code = f"def {name}({arg}):\n" + "\n".join(f"    {line}" for line in body.splitlines()) + "\n"
        item = {"id": identifier, "prompt": prompt, "signature": signature,
                "code": code, "category": group, **tokenizer.example(prompt, code, signature)}
        if pair:
            item["pair"] = pair
        # Only the hand-written reference is executed in Python to establish the expected outputs.
        trusted = {}
        exec(compile(code, "<trusted audit reference>", "exec"), trusted)
        item["cases"] = [{"args": [value], "expected": trusted[name](deepcopy(value))}
                         for value in examples]
        if not grade(code, item):
            raise ValueError(f"Эталон не прошёл проверку: {identifier}")
        return item

    items = [row(f"hand-{i}", "standalone", *task) for i, task in enumerate(STANDALONE)]
    for i, (arg, signature, examples, left, code_a, right, code_b) in enumerate(PAIRS):
        one = row(f"hand-pair-{i}-a", "pairs", arg, signature, left, code_a, examples, str(i))
        two = row(f"hand-pair-{i}-b", "pairs", arg, signature, right, code_b, examples, str(i))
        if grade(one["code"], two) or grade(two["code"], one):
            raise ValueError(f"Ручная проверка не различает ответы пары {i}")
        items.extend((one, two))
    return items


def groups(rows):
    result = defaultdict(list)
    for row in rows:
        if "pair" in row:
            result[row["pair"]].append(row)
    return result


def matched_training(train, heldout):
    available = groups(row for row in train if row["source"] == "order_diverse")
    matched = []
    for heldout_pair in groups(heldout).values():
        target = heldout_pair[0]["pipeline"][1:]

        def distance(pair):
            return (sum(a != b for a, b in zip(pair[0]["pipeline"][1:], target)),
                    abs(sum(len(row["tokens"]) for row in pair)
                        - sum(len(row["tokens"]) for row in heldout_pair)), pair[0]["id"])

        pair_key = min(available, key=lambda key: distance(available[key]))
        for row in available.pop(pair_key):
            literals = [node.value for node in ast.walk(ast.parse(row["code"]))
                        if isinstance(node, ast.Constant) and type(node.value) is int]
            boundary = [sign * number + adjustment for number in literals for sign in (-1, 1)
                        for adjustment in (-1, 0, 1)]
            inputs = [case["args"] for case in heldout_pair[0]["cases"]] + [[boundary]]
            checks = [{"args": args, "expected": oracle(row["code"], row, args)} for args in inputs]
            candidate = {**row, "cases": checks}
            if not grade(row["code"], candidate):
                raise ValueError("Учебный эталон не прошёл проверку")
            matched.append(candidate)
    return matched


def measure(model, tokenizer, rows):
    taken = []
    for row, (code, ended) in zip(rows, generations(model, tokenizer, rows, max_new=128)):
        taken.append({
            "id": row["id"], "pair": row.get("pair"), "passed": grade(code, row),
            "valid_python": parsed_function(code)[0], "ended_at_eos": ended, "code": code,
        })
    grouped = defaultdict(list)
    for item in taken:
        if item["pair"] is not None:
            grouped[item["pair"]].append(item["passed"])
    return {
        "tasks": len(rows), "passed": sum(row["passed"] for row in taken),
        "valid_python": sum(row["valid_python"] for row in taken),
        "answer_token_loss": validation_loss(model, rows, batch_size=4),
        "pairs": len(grouped), "passed_pairs": sum(len(pair) == 2 and all(pair) for pair in grouped.values()),
        "outputs": taken,
    }


def manual_failures(fixtures, recorded):
    counts = Counter()
    for name in ("manual_standalone", "manual_pairs"):
        rows = {row["id"]: row for row in fixtures[name]}
        for item in recorded[name]["outputs"]:
            row, code = rows[item["id"]], item["code"]
            if not item["valid_python"]:
                counts["invalid_python"] += 1
                continue
            if item["passed"]:
                counts["passed"] += 1
                continue
            relaxed = {**row, "signature": None}
            if grade(code, relaxed):
                counts["passes_when_name_ignored"] += 1
                continue
            try:
                for case in row["cases"]:
                    value = oracle(code, relaxed, case["args"])
                    if type(value) is not type(case["expected"]) or value != case["expected"]:
                        counts["wrong_return_values"] += 1
                        break
                else:
                    counts["other"] += 1
            except Unsupported:
                counts["unsupported_or_nonfunction"] += 1
            except (ValueError, TypeError, ArithmeticError, KeyError, IndexError, AttributeError,
                    RecursionError):
                counts["runtime_error"] += 1
    return dict(counts)


def audit(prepared, checkpoints, out, *, comparison=None):
    tokenizer, train, valid, manifest = load_prepared(prepared)
    path = prepared / "diverse-paired-test.jsonl"
    if file_hash(path) != manifest["diverse_order"]["fresh_test_sha256"]:
        raise ValueError("Отложенная выборка изменилась")
    heldout = list(jsonl(path))
    hand = hand_rows(tokenizer)
    seen = {normalize(row["prompt"]) for row in chain(train, valid, heldout)}
    if any(normalize(row["prompt"]) in seen for row in hand):
        raise ValueError("Ручное задание совпало с существующим")
    samples = {
        "paired_training": matched_training(train, heldout),
        "paired_holdout": heldout,
        "manual_standalone": [row for row in hand if row["category"] == "standalone"],
        "manual_pairs": [row for row in hand if row["category"] == "pairs"],
    }
    report = {
        "protocol": "Fixed before generating any answers. One greedy generation per prompt. "
                    "Only the bounded Python subset is scored. Loss is measured on the reference "
                    "answer tokens. Training pairs are matched greedily to held-out triples by "
                    "operations and sample length; exact difficulty may differ.",
        "fixtures": {name: [{key: value for key, value in row.items()
                             if key in {"id", "prompt", "signature", "code", "pair", "category", "cases"}}
                            for row in rows] for name, rows in samples.items()},
        "runs": {},
    }
    if comparison is not None:
        report["comparison"] = comparison
    for label, checkpoint in checkpoints.items():
        model, check_tokenizer, state = restore(checkpoint, cuda_device())
        if check_tokenizer.merges != tokenizer.merges:
            raise ValueError("Токенизаторы контрольной точки и выборки не совпадают")
        result = {"step": state["optimizer"]["step"], "sets": {}}
        for name, rows in samples.items():
            score = measure(model, tokenizer, rows)
            result["sets"][name] = score
            print(label, name, {key: value for key, value in score.items() if key != "outputs"},
                  flush=True)
        result["manual_failures"] = manual_failures(report["fixtures"], result["sets"])
        report["runs"][label] = result
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "before", "current", "late", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    audit(args.prepared, {"before": args.before, "current": args.current, "late": args.late}, args.out)
