"""Build a continuation corpus with independently tested short Python functions."""

import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import random
import shutil

from data import digest, file_hash, load_prepared, normalize, write_jsonl
from functional import grade
from prepare_practice import TASKS as PRACTICE, TRAIN_FORMS


ADDED = (
    ("subtract_value", "n", "Вычти {k} из входного числа", "Верни разность числа и {k}", "return n - {k}"),
    ("cap_upper", "n", "Ограничь число сверху значением {k}", "Верни число, если оно не превышает {k}, иначе верни {k}", "return min(n, {k})"),
    ("cap_lower", "n", "Ограничь число снизу значением {k}", "Замени значения меньше {k} на {k}", "return max(n, {k})"),
    ("count_above", "numbers", "Посчитай элементы списка строго больше {k}", "Верни количество чисел списка, превышающих {k}", "return sum(1 for n in numbers if n > {k})"),
    ("count_value", "numbers", "Посчитай вхождения числа {k} в список", "Верни количество элементов, равных {k}", "return numbers.count({k})"),
    ("sum_above", "numbers", "Сложи только элементы списка больше {k}", "Верни сумму чисел, строго превышающих {k}", "return sum(n for n in numbers if n > {k})"),
    ("sum_multiples", "numbers", "Сложи элементы списка, кратные {k}", "Верни сумму чисел списка, делящихся на {k} без остатка", "return sum(n for n in numbers if n % {k} == 0)"),
    ("keep_below", "numbers", "Оставь только элементы списка меньше {k}", "Верни новый список чисел строго меньше {k} в исходном порядке", "return [n for n in numbers if n < {k}]"),
    ("shift_list", "numbers", "Прибавь {k} к каждому элементу списка", "Верни список чисел, увеличенных на {k}", "return [n + {k} for n in numbers]"),
    ("drop_first", "items", "Убери первые {k} элементов списка и верни оставшиеся", "Верни копию хвоста списка после первых {k} элементов", "return items[{k}:]"),
    ("prefix_chars", "s", "Возьми не более {k} символов с начала строки", "Верни первые {k} символов строки", "return s[:{k}]"),
    ("suffix_chars", "s", "Возьми не более {k} символов с конца строки", "Верни последние {k} символов строки", "return s[-{k}:]"),
    ("count_spaces", "s", "Посчитай обычные пробелы в строке", "Верни число символов пробела, включая пробелы по краям", "return s.count(' ')"),
    ("join_commas", "words", "Соедини строки списка через запятую без пробелов", "Склей слова списка, вставляя между ними запятую", "return ','.join(words)"),
    ("word_lengths", "words", "Верни список длин всех переданных слов", "Замени каждую строку в списке её длиной", "return [len(word) for word in words]"),
    ("odd_sum", "numbers", "Сложи только нечётные числа списка", "Верни сумму всех нечётных элементов", "return sum(n for n in numbers if n % 2 != 0)"),
    ("first_or_zero", "items", "Верни первый элемент списка, для пустого списка верни ноль", "Возьми первый элемент или 0, если список пуст", "return items[0] if items else 0"),
)


UNSEEN = (
    ("sum_negative_squares", "numbers", "Сложи квадраты отрицательных элементов списка", "Верни сумму квадратов только тех чисел, которые меньше нуля", "return sum(n * n for n in numbers if n < 0)"),
    ("strip_and_lower", "s", "Сними пробелы по краям строки и переведи результат в нижний регистр", "Обрежь пробельные символы по краям и сделай все буквы строчными", "return s.strip().lower()"),
    ("lower_words_reversed", "s", "Переведи строку в нижний регистр и разверни порядок слов, разделив их одним пробелом", "Верни слова строки в обратном порядке строчными буквами через один пробел", "return ' '.join(s.lower().split()[::-1])"),
    ("count_outside", "numbers", "Посчитай числа за пределами от −{k} до {k} включительно", "Верни число элементов, модуль которых строго больше {k}", "return sum(1 for n in numbers if abs(n) > {k})"),
    ("replace_below_zero", "numbers", "Замени отрицательные числа списка нулями, сохрани порядок", "Верни новый список с нулём на месте каждого отрицательного числа", "return [max(0, n) for n in numbers]"),
    ("both_divisors", "n", "Проверь, делится ли число и на 2, и на {k}", "Верни True, если целое кратно одновременно двум и {k}", "return n % 2 == 0 and n % {k} == 0"),
    ("sum_of_odd_length_words", "words", "Сложи длины слов с нечётным числом символов", "Верни сумму длин только тех строк списка, длина которых нечётна", "return sum(len(word) for word in words if len(word) % 2 != 0)"),
    ("mean_above_zero", "numbers", "Найди среднее положительных чисел списка и верни ноль, если их нет", "Вычисли среднее арифметическое элементов больше нуля с нулём для пустого результата", "positive = [n for n in numbers if n > 0]\nreturn sum(positive) / len(positive) if positive else 0"),
)


EVAL_FORMS = ("Что должна делать функция на Python? {task}.",
              "Дано описание одной функции. {task}. Напиши её.",
              "Реши короткую задачу на Python: {task}.",
              "Реализуй на Python следующее поведение. {task}.")


def input_cases(args, k, name):
    numbers = [[], [0], [k], [-k, k, k + 1, k - 1, -3, 0],
               [9, 8, 3, 2, -20, 1, 3], [k, k, 0, k, k + 1], [k - 1, k + 2, 2 * k],
               list(range(-k - 1, k + 2)), list(range(k + 3, -k - 2, -1))]
    strings = ["", "A", " ВоТ  Слова\tX ", " a b  a ", "NoSpace"]
    if args in {"items", "numbers"}:
        return [(v,) for v in numbers]
    if args == "words":
        return [(v,) for v in [[], ["a"], ["", "abc", "да"], ["Слово", "A", "a", ""]]]
    if args == "s":
        if name != "repeat_text":
            pattern = " A b c éж " * 20
            strings.extend(pattern[:length] for length in (k - 1, k, k + 1, 2 * k + 3))
        return [(s,) for s in strings]
    if args == "n":
        # A dense range distinguishes incorrect divisors even when one divides the other.
        values = [*range(-2 * k - 3, 2 * k + 4), 101, -101, 2 * k + 3]
        return [(n,) for n in dict.fromkeys(values)]
    raise ValueError(f"Недостающие тестовые входы для {args!r}")


def row_for(bpe, task, k, wording, signature, group, *, tests=False, case_factory=input_cases):
    name, args, _, _, body = task
    code = "def " + name + "(" + args + "):\n"
    code += "".join("    " + line + "\n" for line in body.format(k=k).splitlines())
    row = {"id": "general-" + digest(wording)[:18], "source": "generalization",
           "family": name, "category": group, "prompt": wording, "code": code,
           "signature": signature, "value": k, **bpe.example(wording, code, signature)}
    if tests:
        # Only the hand-written reference body is executed to compute expected outputs.
        trusted = {}
        exec(compile(code, "<trusted reference>", "exec"), trusted)
        row["cases"] = [{"args": list(inputs), "expected": trusted[name](*deepcopy(inputs))}
                        for inputs in case_factory(args, k, name)]
        if not grade(code, row):
            raise AssertionError(f"Проверяющий интерпретатор не согласен с Python для {name}")
    return row


def prepare(base, out):
    bpe, original, _, manifest = load_prepared(base)
    train, valid, test = list(original), [], []
    seen = {normalize(row["prompt"]) for row in original}
    tasks = tuple(task for task in PRACTICE if "{k}" in task[-1]) + ADDED
    rng = random.Random(58)
    for i, task in enumerate(tasks):
        name, args, one, two, body = task
        signature = f"{name}({args})"
        templates = (one, two)
        numeric = "{k}" in body
        # Each held-out literal is seen with other families, while 61 and 83 are extra probes.
        reserved = [k for k in range(23, 50) if (k + i) % 5 == 0] if numeric else []
        values = [k for k in range(2, 50) if k not in reserved] if numeric else [5]
        tuning = reserved[:2] if numeric else [5, 5]
        final = reserved[2:4] + [61, 83] if numeric else [5, 5, 5, 5]
        for split, constants, forms in ((valid, tuning, EVAL_FORMS[:2]),
                                        (test, final, EVAL_FORMS)):
            for j, k in enumerate(constants):
                group = ("larger_constant" if k in {61, 83} else
                         "held_out_constant" if numeric else "new_wording")
                description = forms[j].format(task=templates[j % 2].format(k=k))
                if split is test and j < 2:
                    description += " Верни только функцию."
                assert normalize(description) not in seen
                seen.add(normalize(description))
                split.append(row_for(bpe, task, k, description, signature if j % 3 != 2 else None,
                                     group, tests=True))
        combinations = list(product(values, templates, TRAIN_FORMS))
        rng.shuffle(combinations)
        for j, (k, wording, form) in enumerate(combinations[:260]):
            prompt = form.format(task=wording.format(k=k))
            if j % 4 == 0:
                prompt += f" Имя функции — {name}."
            key = normalize(prompt)
            if key in seen:
                continue
            seen.add(key)
            train.append(row_for(bpe, task, k, prompt, signature if j % 2 == 0 else None, "train"))

    for task in UNSEEN:
        name, args, one, two, _ = task
        for j, template in enumerate((one, two, one)):
            k = (9, 24, 57)[j]
            prompt = EVAL_FORMS[j].format(task=template.format(k=k))
            assert normalize(prompt) not in seen
            seen.add(normalize(prompt))
            signature = f"{name}({args})" if j < 2 else None
            test.append(row_for(bpe, task, k, prompt, signature, "unseen_family", tests=True))
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base / "tokenizer.json", out / "tokenizer.json")
    for name, rows in (("train", train), ("valid", valid), ("test", test)):
        if any(len(row["tokens"]) > 513 for row in rows):
            raise ValueError("Подготовленный пример выходит за пределы контекста")
        write_jsonl(out / f"{name}.jsonl", rows)
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["counts"] = {"train": {"accepted": len(train)}, "valid": {"accepted": len(valid)},
                          "test": {"accepted": len(test)}}
    manifest["generalization"] = {"base_training_pairs": len(original), "added_pairs": len(train) - len(original),
                                  "practice_families": len(tasks), "unseen_families": len(UNSEEN),
                                  "test_sha256": file_hash(out / "test.jsonl")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({**manifest["counts"], **manifest["generalization"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.out)
