"""Prepare licensed instruction data without executing dataset code."""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import textwrap
from urllib.request import urlopen

from tokenizer import ByteBPE


SOURCE = "https://huggingface.co/datasets/SonexaAI/Medium-Life-Dataset-ru-eng"
SOURCE_REVISION = "cf5d4ff9447454210524fcc452afeba5b2a9aa8e"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
BENCHMARK = "https://huggingface.co/datasets/NLPCoreTeam/humaneval_ru"
BENCHMARK_REVISION = "c962ba63cfd40a8ae7eeedd77964cb15cc017137"
MIN_TRAIN = 1000
FENCE = re.compile(r"(?m)^[ \t]*\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)(?:^[ \t]*\x60{3}[ \t]*$)",
                   re.IGNORECASE | re.DOTALL)
CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)


def jsonl(path):
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as dst:
        for row in rows:
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def ast_key(tree):
    return digest(ast.dump(tree, include_attributes=False))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def download(source_dir, benchmark_path):
    source_dir.mkdir(parents=True, exist_ok=True)
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    if benchmark_path.suffix != ".parquet":
        raise ValueError("Для автоматической загрузки укажите файл HumanEval-ru .parquet")
    for path, url in (
        (source_dir / "train.jsonl", f"{SOURCE}/resolve/{SOURCE_REVISION}/train.jsonl"),
        (source_dir / "test.jsonl", f"{SOURCE}/resolve/{SOURCE_REVISION}/test.jsonl"),
        (benchmark_path, f"{BENCHMARK}/resolve/{BENCHMARK_REVISION}/ruhumaneval.parquet"),
    ):
        partial = path.with_suffix(path.suffix + ".part")
        print(f"Загрузка {path.name}", flush=True)
        with urlopen(url, timeout=60) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        partial.replace(path)
    (source_dir / "source.json").write_text(json.dumps({"sha": SOURCE_REVISION}),
                                           encoding="utf-8")


def extract_function(reply):
    reply = reply.strip()
    blocks = FENCE.findall(reply)
    if len(blocks) > 1:
        return None, "multiple_blocks"
    code = textwrap.dedent(blocks[0] if blocks else reply).strip("\n") + "\n"
    if len(code) > 3000 or len(code.splitlines()) > 60:
        return None, "length"
    try:
        tree = ast.parse(code)
        compile(tree, "<dataset>", "exec")
    except (SyntaxError, ValueError):
        return None, "syntax"
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    allowed = (ast.FunctionDef, ast.Import, ast.ImportFrom)
    if len(functions) != 1 or any(not isinstance(node, allowed) for node in tree.body):
        return None, "not_one_function"
    return (code, tree, functions[0]), None


def candidate(row):
    if (row.get("language"), row.get("type"), row.get("programming_language")) != (
            "ru", "coding", "Python"):
        return None, "category"
    messages = row.get("messages", [])
    if len(messages) < 2 or [m.get("role") for m in messages[:2]] != ["user", "assistant"]:
        return None, "dialogue"
    prompt = messages[0]["content"].strip()
    if not CYRILLIC.search(prompt) or not 8 <= len(prompt) <= 1500:
        return None, "prompt"
    extracted, rejection = extract_function(messages[1]["content"])
    if rejection:
        return None, rejection
    code, tree, function = extracted
    return {"id": row["id"], "prompt": prompt, "code": code,
            "prompt_key": digest(normalize(prompt)), "code_key": ast_key(tree),
            "function_key": ast_key(function)}, None


def load_benchmark(path):
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Установите pyarrow для чтения HumanEval-ru в Parquet") from exc
        return pq.read_table(path).to_pylist()
    return list(jsonl(path))


def split_rows(path, benchmark_prompts, benchmark_functions, seen):
    counts = Counter()
    retained = []
    for row in jsonl(path):
        counts["read"] += 1
        item, rejected = candidate(row)
        if rejected:
            counts[rejected] += 1
            continue
        if item["prompt_key"] in benchmark_prompts or item["function_key"] in benchmark_functions:
            counts["benchmark_overlap"] += 1
            continue
        keys = [("prompt", item.pop("prompt_key")), ("code", item.pop("code_key"))]
        if any(key in seen for key in keys):
            counts["duplicate"] += 1
            continue
        seen.update(keys)
        del item["function_key"]
        retained.append(item)
    counts["unique"] = len(retained)
    return retained, counts


def prepare(source_dir, benchmark_path, dest):
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((source_dir / "source.json").read_text(encoding="utf-8"))
    benchmark = load_benchmark(benchmark_path)
    if len(benchmark) != 164 or len({row["task_id"] for row in benchmark}) != 164:
        raise ValueError("Для проверки пересечений требуется полный HumanEval-ru из 164 задач")
    prompts, functions = set(), set()
    for task in benchmark:
        for key in ("docstring", "instruction", "instruction_noexamples"):
            prompts.add(digest(normalize(task[key])))
        tree = ast.parse(task["prompt"] + task["canonical_solution"])
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                # Dataset answers often omit the benchmark's descriptive docstring.
                if ast.get_docstring(node):
                    node.body.pop(0)
                functions.add(ast_key(node))
    seen = set()
    train, train_counts = split_rows(source_dir / "train.jsonl", prompts, functions, seen)
    valid, valid_counts = split_rows(source_dir / "test.jsonl", prompts, functions, seen)
    tokenizer = ByteBPE.fit(text for row in train for text in (row["prompt"], row["code"]))
    (dest / "tokenizer.json").write_text(json.dumps(tokenizer.merges), encoding="utf-8")
    for rows, counts, name in ((train, train_counts, "train"), (valid, valid_counts, "valid")):
        examples = []
        for i, row in enumerate(rows):
            signature = None
            # Include the optional signature on a repeatable subset of tasks.
            if i % 2:
                function = next(node for node in ast.parse(row["code"]).body
                                if isinstance(node, ast.FunctionDef))
                signature = function.name + "(" + ast.unparse(function.args) + ")"
                if function.returns:
                    signature += " -> " + ast.unparse(function.returns)
            tokens = tokenizer.example(row["prompt"], row["code"], signature)
            if len(tokens["tokens"]) > 513:
                counts["context"] += 1
            else:
                examples.append({**row, **tokens, "signature": signature})
        counts["accepted"] = len(examples)
        write_jsonl(dest / (name + ".jsonl"), examples)
    usable = train_counts["accepted"] >= MIN_TRAIN and valid_counts["accepted"] > 0
    manifest = {
        "source": SOURCE, "author": "SonexaAI", "source_revision": meta["sha"],
        "license": LICENSE, "benchmark": BENCHMARK, "benchmark_license": "MIT",
        "benchmark_revision": BENCHMARK_REVISION, "benchmark_sha256": file_hash(benchmark_path),
        "train_source_sha256": file_hash(source_dir / "train.jsonl"),
        "test_source_sha256": file_hash(source_dir / "test.jsonl"),
        "changes": "Filtered first Russian Python exchanges, extracted code, split and deduplicated.",
        "counts": {"train": dict(train_counts), "valid": dict(valid_counts)},
        "ready_for_training": usable, "min_train": MIN_TRAIN,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_prepared(path):
    tokenizer = ByteBPE(json.loads((path / "tokenizer.json").read_text(encoding="utf-8")))
    train = list(jsonl(path / "train.jsonl"))
    valid = list(jsonl(path / "valid.jsonl"))
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return tokenizer, train, valid, manifest
