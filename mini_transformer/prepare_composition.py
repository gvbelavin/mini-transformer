"""Extend the training corpus with compositional functions and varied numeric conditions."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random
import shutil

from data import file_hash, jsonl, load_prepared, normalize, write_jsonl
from prepare_generalization import input_cases, row_for
from prepare_practice import TASKS as PRACTICE, TRAIN_FORMS


COMPOSED = (
    ("count_even_above", "numbers", "Посчитай чётные числа строго больше {k}", "Верни количество элементов, которые чётные и превышают {k}", "return sum(1 for n in numbers if n > {k} and n % 2 == 0)"),
    ("sum_below_squares", "numbers", "Сложи квадраты элементов списка, которые меньше {k}", "Вычисли сумму квадратов чисел строго ниже {k}", "return sum(n * n for n in numbers if n < {k})"),
    ("keep_small_abs", "numbers", "Оставь числа, чей модуль не превышает {k}, в прежнем порядке", "Верни список чисел с абсолютным значением не больше {k}", "return [n for n in numbers if abs(n) <= {k}]"),
    ("double_after_cutoff", "numbers", "Удвой только элементы строго больше {k}, остальные оставь как есть", "Преобразуй список с сохранением порядка: каждое число больше {k} замени его удвоенным значением", "return [n * 2 if n > {k} else n for n in numbers]"),
    ("count_word_longer", "words", "Посчитай строки, длиннее {k} символов", "Верни количество слов с длиной строго больше {k}", "return sum(1 for word in words if len(word) > {k})"),
    ("clamp_to_limit", "n", "Ограничь число диапазоном от нуля до {k}", "Верни 0 для отрицательного числа, {k} для числа больше {k}, иначе исходное число", "return min(max(0, n), {k})"),
    ("multiply_if_negative", "n", "Умножь число на {k}, только если оно отрицательное", "При отрицательном входе верни произведение на {k}, в остальных случаях верни само число", "return n * {k} if n < 0 else n"),
    ("offset_after_mod", "n", "Прибавь единицу к остатку от деления числа на {k}", "Верни остаток от деления целого числа на {k} плюс 1", "return n % {k} + 1"),
    ("last_list_or_value", "items", "Верни последний элемент списка, для пустого списка верни {k}", "Возьми последний элемент или число {k}, когда список пуст", "return items[-1] if items else {k}"),
    ("repeat_last_char", "s", "Повтори последний символ строки {k} раз, пустая строка даёт пустой результат", "Верни строку из {k} копий последнего символа. Для пустого ввода верни пустую строку", "return s[-1:] * {k}"),
    ("uppercase_prefix", "s", "Переведи первые {k} символов строки в верхний регистр, остальные сохрани", "Верни строку, изменив регистр на верхний только в префиксе длиной до {k}", "return s[:{k}].upper() + s[{k}:]"),
    ("remove_value", "numbers", "Удали из списка все вхождения {k}, сохрани порядок", "Верни числа исходного списка, которые не равны {k}", "return [n for n in numbers if n != {k}]"),
    ("short_words_upper", "words", "Оставь слова длиной не больше {k} и переведи их в верхний регистр", "Верни строки длиной до {k} включительно в верхнем регистре и исходном порядке", "return [word.upper() for word in words if len(word) <= {k}]"),
    ("return_number", "", "Верни целое число {k} из функции без аргументов", "Напиши функцию без параметров, результатом которой будет {k}", "return {k}"),
    ("sum_even_squares", "numbers", "Сложи квадраты только чётных чисел списка", "Верни сумму квадратов чётных элементов входного списка", "return sum(n * n for n in numbers if n % 2 == 0)"),
    ("reverse_words", "s", "Верни слова строки в обратном порядке через один пробел", "Раздели строку по пробельным символам, разверни слова и соедини через пробел", "return ' '.join(s.split()[::-1])"),
    ("trim_then_count", "s", "Удали пробельные символы по краям и верни длину оставшейся строки", "Измерь длину строки после обрезки пробельных символов по краям", "return len(s.strip())"),
    ("unique_sorted", "items", "Удали повторы из списка чисел и верни числа по возрастанию", "Верни отсортированный по возрастанию список уникальных чисел", "return sorted(dict.fromkeys(items))"),
    ("multiply_positive", "numbers", "Утрой положительные элементы списка, остальные оставь такими же", "Верни новый список, заменив числа больше нуля на их произведения с 3", "return [n * 3 if n > 0 else n for n in numbers]"),
)

NOVEL = (
    ("sum_odd_cubes", "numbers", "Сложи кубы нечётных чисел списка", "Верни сумму третьих степеней только нечётных элементов", "return sum(n ** 3 for n in numbers if n % 2 != 0)"),
    ("upper_suffix", "s", "Переведи последние {k} символов в верхний регистр, сохранив остальную строку", "Измени на верхний регистр только суффикс длиной до {k} символов", "return s[:-{k}] + s[-{k}:].upper()"),
    ("count_exact_length", "words", "Посчитай слова длиной ровно {k} символов", "Верни число строк с длиной в точности {k}", "return sum(1 for word in words if len(word) == {k})"),
    ("first_even_above", "numbers", "Найди первое чётное число строго больше {k}, при отсутствии верни 0", "Верни первый подходящий элемент списка: он должен быть чётным и больше {k}. Если его нет, верни ноль", "for n in numbers:\n    if n > {k} and n % 2 == 0:\n        return n\nreturn 0"),
    ("mean_odd_above", "numbers", "Найди среднее нечётных чисел больше {k}. Верни 0, если таких чисел нет", "Вычисли среднее арифметическое нечётных элементов строго больше {k}, с нулём для пустого результата", "values = [n for n in numbers if n > {k} and n % 2 != 0]\nreturn sum(values) / len(values) if values else 0"),
    ("strip_and_upper", "s", "Обрежь пробельные символы по краям и сделай все буквы заглавными", "Верни строку в верхнем регистре после удаления пробельных символов с концов", "return s.strip().upper()"),
    ("count_long_ending_a", "words", "Посчитай слова длиной не меньше {k}, которые оканчиваются на латинскую a", "Верни количество строк длиной хотя бы {k} с последней строчной латинской буквой a", "return sum(1 for word in words if len(word) >= {k} and word.endswith('a'))"),
    ("sum_clamped_negatives", "numbers", "Оставь отрицательным числам значения не ниже минус {k}, остальные числа замени нулём и сложи всё", "Замени каждое число его значением, ограниченным диапазоном от −{k} до нуля, и верни сумму", "return sum(max(-{k}, min(n, 0)) for n in numbers)"),
)

EXTEND = {"add_constant", "multiply_constant", "is_multiple", "integer_quotient", "take_first", "take_last"}
RESERVED = {61, 83}
VALIDATE_WITH = ("Пусть функция на Python делает следующее. {task}.",
                 "Требуется реализация на Python. {task}.")
TEST_WITH = ("У меня маленькая задача для функции. {task}.",
             "Сделай это одной функцией на Python: {task}.",
             "Нужно получить такой результат. {task}. Верни функцию.",
             "Составь короткую функцию на Python по условию: {task}.")


def cases(args, value, name):
    if not args:
        return [()]
    if args == "words":
        below = "b" * (value - 1)
        exact = "a" * value
        above = "b" * (value + 1)
        return [([],), ([""],), ([below, exact, above],),
                ([above + "a", below, "Z" * value, exact],),
                (["a", "Мир", "XYZ", exact, exact],)]
    if name == "repeat_last_char":
        return [(s,) for s in ("", "b", " Aé ", "тест", "ABC", "🙂")]
    return input_cases(args, value, name)


def prepare(base, out):
    tokenizer, original, original_valid, manifest = load_prepared(base)
    original_test = list(jsonl(base / "test.jsonl"))
    missing_values = defaultdict(set)
    for row in original_valid + original_test:
        missing_values[row["family"]].add(row["value"])
    used = {normalize(row["prompt"]) for row in original + original_valid + original_test}
    train, valid, test = list(original), [], []
    rng = random.Random(127)

    def add(task, value, prompt, sig, split, label):
        key = normalize(prompt)
        if key in used:
            if split is train:
                return
            raise ValueError(f"Дубликат отложенной задачи: {task[0]}")
        used.add(key)
        split.append(row_for(tokenizer, task, value, prompt, sig, label, tests=split is not train,
                             case_factory=cases))

    for i, task in enumerate(COMPOSED):
        name, args, one, two, body = task
        signature = f"{name}({args})"
        numeric = "{k}" in body
        reserve = rng.sample([k for k in range(13, 99) if k not in RESERVED], 4)
        for split, forms, values in ((valid, VALIDATE_WITH, reserve[:2]),
                                     (test, TEST_WITH, reserve[2:] + [107, 119])):
            for j, (form, k) in enumerate(zip(forms, values)):
                prompt = form.format(task=(one, two)[j % 2].format(k=k))
                category = ("unseen_literal_range" if k > 100 else "new_literal_for_task") if numeric else "reworded_composition"
                add(task, k, prompt, signature if (i + j) % 4 != 0 else None, split, category)
        allowed = [k for k in range(2, 101) if k not in RESERVED and k not in reserve] if numeric else [5]
        for k in allowed:
            forms = list(product((one, two), TRAIN_FORMS))
            subset = rng.sample(forms, 3) if numeric else forms
            for j, (text, form) in enumerate(subset):
                prompt = form.format(task=text.format(k=k))
                if j % 4 == 2:
                    prompt += f" Имя функции — {name}."
                add(task, k, prompt, signature if (k + j) % 3 != 0 else None, train, "training")

    for task in PRACTICE:
        name, args, one, two, _ = task
        if name not in EXTEND:
            continue
        for k in range(50, 101):
            if k in RESERVED or k in missing_values[name]:
                continue
            for j, text in enumerate((one, two)):
                prompt = TRAIN_FORMS[(k + j) % len(TRAIN_FORMS)].format(task=text.format(k=k))
                add(task, k, prompt, f"{name}({args})" if (k + j) % 2 else None, train, "training")

    for name_i, task in enumerate(NOVEL):
        name, args, one, two, _ = task
        for j, form in enumerate(TEST_WITH[:3]):
            k = (9, 24, 57)[j]
            prompt = form.format(task=(one, two)[j % 2].format(k=k))
            add(task, k, prompt, f"{name}({args})" if (name_i + j) % 3 else None, test,
                "unseen_composition")

    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(base / "tokenizer.json", out / "tokenizer.json")
    for split_name, rows in (("train", train), ("valid", valid), ("test", test)):
        if any(len(row["tokens"]) > 513 for row in rows):
            raise ValueError("Подготовленный пример выходит за пределы контекста")
        write_jsonl(out / f"{split_name}.jsonl", rows)
    manifest["parent_manifest_sha256"] = file_hash(base / "manifest.json")
    manifest["counts"] = {"train": {"accepted": len(train)}, "valid": {"accepted": len(valid)},
                          "test": {"accepted": len(test)}}
    manifest["composition"] = {"base_training_pairs": len(original), "added_pairs": len(train) - len(original),
                               "added_families": len(COMPOSED), "reserved_families": len(NOVEL),
                               "source": "locally generated deterministic reference functions",
                               "previous_test_sha256": file_hash(base / "test.jsonl")}
    manifest["generalization"]["test_sha256"] = file_hash(out / "test.jsonl")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({**manifest["counts"], **manifest["composition"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.base, args.out)
