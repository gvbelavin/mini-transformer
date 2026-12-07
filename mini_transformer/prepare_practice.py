"""Extend the training corpus with small, deterministic Python functions."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import shutil

from data import digest, file_hash, load_prepared, normalize, write_jsonl


# Each entry specifies the function name, arguments, two task wordings, and reference body.
TASKS = (
    ("is_even", "n", "Проверь, что целое число чётное", "Верни True для чётного числа", "return n % 2 == 0"),
    ("is_odd", "n", "Проверь, что целое число нечётное", "Верни True для нечётного числа", "return n % 2 != 0"),
    ("is_positive", "n", "Проверь, что число больше нуля", "Определи, положительно ли число", "return n > 0"),
    ("is_multiple", "n", "Проверь, делится ли число на {k} без остатка", "Верни True, если целое число кратно {k}", "return n % {k} == 0"),
    ("add_constant", "n", "Прибавь к числу {k}", "Увеличь входное число на {k}", "return n + {k}"),
    ("multiply_constant", "n", "Умножь входное число на {k}", "Верни произведение числа и {k}", "return n * {k}"),
    ("integer_remainder", "n", "Найди остаток от деления числа на {k}", "Верни остаток от деления входного целого на {k}", "return n % {k}"),
    ("integer_quotient", "n", "Выполни целочисленное деление на {k}", "Раздели входное число на {k} нацело с округлением вниз", "return n // {k}"),
    ("square", "n", "Возведи число в квадрат", "Верни квадрат входного числа", "return n * n"),
    ("cube", "n", "Возведи число в куб", "Верни третью степень входного числа", "return n ** 3"),
    ("absolute", "n", "Верни абсолютное значение числа", "Вычисли модуль входного числа", "return abs(n)"),
    ("negate", "n", "Поменяй знак числа", "Верни число с противоположным знаком", "return -n"),
    ("add_numbers", "a, b", "Сложи два числа", "Верни сумму двух аргументов", "return a + b"),
    ("multiply_numbers", "a, b", "Перемножь два числа", "Вычисли произведение двух аргументов", "return a * b"),
    ("smaller", "a, b", "Найди меньшее из двух чисел", "Верни минимум двух аргументов", "return min(a, b)"),
    ("bigger", "a, b", "Найди большее из двух чисел", "Верни максимум двух аргументов", "return max(a, b)"),
    ("sum_list", "numbers", "Сложи все элементы списка чисел", "Верни сумму элементов списка целых чисел", "return sum(numbers)"),
    ("list_size", "items", "Найди число элементов списка", "Верни длину переданного списка", "return len(items)"),
    ("reverse_list", "items", "Разверни список в обратном порядке и верни копию", "Верни новый список с элементами в обратном порядке", "return items[::-1]"),
    ("sort_list", "items", "Верни новый список, отсортированный по возрастанию", "Отсортируй элементы списка по возрастанию с возвратом копии", "return sorted(items)"),
    ("list_has", "items, value", "Проверь наличие значения в списке", "Верни True, если второй аргумент содержится в первом списке", "return value in items"),
    ("sum_squares", "numbers", "Верни сумму квадратов элементов списка", "Возведи каждый элемент списка в квадрат и сложи результаты", "return sum(n * n for n in numbers)"),
    ("keep_even", "numbers", "Оставь только чётные числа в исходном порядке", "Верни новый список чётных элементов входного списка", "return [n for n in numbers if n % 2 == 0]"),
    ("keep_positive", "numbers", "Оставь строго положительные элементы списка", "Верни список чисел больше нуля, сохраняя исходный порядок", "return [n for n in numbers if n > 0]"),
    ("keep_above", "numbers", "Оставь числа строго больше {k} в исходном порядке", "Верни список элементов, превышающих {k}", "return [n for n in numbers if n > {k}]"),
    ("scale_list", "numbers", "Умножь каждый элемент списка на {k}", "Верни список, где все исходные числа умножены на {k}", "return [n * {k} for n in numbers]"),
    ("reverse_string", "s", "Разверни строку задом наперёд", "Верни символы строки в обратном порядке", "return s[::-1]"),
    ("is_palindrome", "s", "Проверь палиндром с учётом регистра и пробелов", "Сравни строку с её разворотом, ничего не меняя в символах", "return s == s[::-1]"),
    ("uppercase", "s", "Переведи строку в верхний регистр", "Верни строку с заглавными буквами", "return s.upper()"),
    ("lowercase", "s", "Переведи строку в нижний регистр", "Верни строку, приведённую к строчным буквам", "return s.lower()"),
    ("trim", "s", "Удали пробельные символы только с краёв строки", "Обрежь пробельные символы в начале и конце строки", "return s.strip()"),
    ("word_count", "s", "Посчитай количество слов, разделённых пробельными символами", "Верни число слов в строке, используя пробельные разделители", "return len(s.split())"),
    ("starts_with", "s, prefix", "Проверь, начинается ли строка с заданного префикса", "Верни True, если первая строка имеет вторую как префикс", "return s.startswith(prefix)"),
    ("repeat_text", "s", "Повтори строку {k} раз подряд", "Верни строку, повторённую {k} раз без разделителя", "return s * {k}"),
    ("take_first", "items", "Верни копию первых {k} элементов списка", "Возьми не более {k} элементов с начала списка", "return items[:{k}]"),
    ("take_last", "items", "Верни копию последних {k} элементов списка", "Возьми не более {k} элементов с конца списка", "return items[-{k}:]"),
    ("join_words", "words", "Соедини строки списка через один пробел", "Верни слова списка одной строкой, разделив их пробелами", "return ' '.join(words)"),
    ("remove_spaces", "s", "Удали все обычные пробелы из строки", "Убери символ пробела везде в переданной строке", "return s.replace(' ', '')"),
    ("unique_items", "items", "Удали дубликаты с сохранением порядка и верни список хешируемых элементов", "В списке хешируемых значений оставь только первые вхождения", "return list(dict.fromkeys(items))"),
    ("safe_average", "numbers", "Вычисли среднее списка чисел, для пустого списка верни ноль", "Верни среднее арифметическое или 0 при отсутствии элементов", "if not numbers:\n    return 0\nreturn sum(numbers) / len(numbers)"),
)

TRAIN_FORMS = (
    "{task}.", "Напиши функцию на Python. {task}.",
    "{task}. Нужна функция на Python.", "Задача для Python. {task}.",
    "Реализуй функцию. {task}.", "Требование к функции: {task}.",
    "{task}. Дай только код.", "Сделай короткую функцию. {task}.",
)


def example(bpe, family, name, args, prompt, body, signature, category):
    code = "def " + name + "(" + args + "):\n"
    code += "".join("    " + line + "\n" for line in body.splitlines())
    compile(code, "<reference>", "exec")
    return {"id": f"practice-{family}-{digest(prompt)[:16]}", "source": "practice", "family": family,
            "prompt": prompt, "signature": signature, "code": code, "category": category,
            **bpe.example(prompt, code, signature)}


def make_practice(bpe):
    rng = random.Random(23)
    train, valid = [], []
    for family, args, first, second, body in TASKS:
        constants = (2, 3, 4, 5, 6, 8, 10, 12, 16, 20) if "{k}" in body else (0,)
        options = list(product(constants, (first, second), TRAIN_FORMS,
                               (family, family + "_value", family + "_result")))
        rng.shuffle(options)
        for i, (k, task, form, name) in enumerate(options[:112]):
            prompt = form.format(task=task.format(k=k))
            if name != family or i % 3 == 0:
                prompt += f" Имя функции — {name}."
            signature = name + "(" + args + ")" if i % 2 == 0 else None
            train.append(example(bpe, family, name, args, prompt, body.format(k=k),
                                 signature, "train"))
        for i, (k, text) in enumerate(((3, first), (7, second), (11, first))):
            task = text.format(k=k)
            prompt = (f"Как это записать на Python? {task}.",
                      f"Нужна небольшая Python-функция для задачи «{task}».",
                      f"Есть входные данные. {task}. Покажи реализацию.")[i]
            category = "new_constant" if "{k}" in body and i else "new_wording"
            sig = family + "(" + args + ")" if i != 2 else None
            valid.append(example(bpe, family, family, args, prompt, body.format(k=k), sig, category))
    return train, valid


def prepare(base, out):
    bpe, original_train, original_valid, manifest = load_prepared(base)
    practice_train, valid = make_practice(bpe)
    seen = {normalize(row["prompt"]) for row in original_train + original_valid + valid}
    filtered = []
    for row in practice_train:
        key = normalize(row["prompt"])
        if key in seen:
            continue
        seen.add(key)
        filtered.append(row)
    train = original_train + filtered
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in valid)
    assert all(len(row["tokens"]) <= 513 for row in filtered + valid)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base / "tokenizer.json", out / "tokenizer.json")
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "valid.jsonl", valid)
    manifest["practice"] = {"families": len(TASKS), "added_train": len(filtered),
                            "validation": len(valid), "original_validation": len(original_valid),
                            "unseen_constants_in_validation": sum(row["category"] == "new_constant"
                                                                  for row in valid)}
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["counts"] = {"train": {"accepted": len(train)}, "valid": {"accepted": len(valid)}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["practice"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.out)
