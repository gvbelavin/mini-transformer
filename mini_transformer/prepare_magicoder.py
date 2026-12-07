"""Prepare Russian Python prompts from Magicoder with a local OPUS-MT model."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import sys
from urllib.request import urlopen

from data import (BENCHMARK, BENCHMARK_REVISION, CYRILLIC, MIN_TRAIN, ast_key, extract_function,
                  digest, file_hash, jsonl, load_benchmark, normalize, write_jsonl)
from tokenizer import ByteBPE


SOURCE = "https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K"
REVISION = "5f839b1f368a76b161028bb9edff055db34022b2"
TRANSLATOR = "https://huggingface.co/Helsinki-NLP/opus-mt-en-ru"
TRANSLATOR_REVISION = "bb09c99d180016eac6819df3dae68edb1690fdee"
TRANSLATOR_FILES = ("config.json", "generation_config.json", "pytorch_model.bin",
                    "source.spm", "target.spm", "tokenizer_config.json", "vocab.json")
ASSET_SIZES = {"data-oss_instruct-decontaminated.jsonl": 203201169,
               "pytorch_model.bin": 306991893}
FENCED_CODE = re.compile(r"(?m)^[ \t]*\x60{3}")
INLINE = re.compile(r"\x60([^\x60\n]+)\x60")
MARKER = re.compile(r"Z\s*X\s*Q\s*(\d+)\s*Q\s*X\s*Z", re.IGNORECASE)
EXAMPLES = re.compile(
    r"(?im)^[ \t]*(?:#{1,5}[ \t]+)?\*{0,2}"
    r"(?:examples?(?:[ \t]+(?:usage|input|output|\d+))?|sample(?:[ \t]+(?:usage|input|output))?)"
    r"\*{0,2}[ \t]*:?\*{0,2}[ \t]*(?:$|\n)"
)


def download_assets(source, model_dir, benchmark):
    source.parent.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    if not benchmark.exists() and benchmark.suffix != ".parquet":
        raise ValueError("Для загрузки HumanEval-ru укажите путь к файлу .parquet")
    benchmark.parent.mkdir(parents=True, exist_ok=True)
    urls = [(source, f"{SOURCE}/resolve/{REVISION}/data-oss_instruct-decontaminated.jsonl")]
    urls.append((benchmark, f"{BENCHMARK}/resolve/{BENCHMARK_REVISION}/ruhumaneval.parquet"))
    urls.extend((model_dir / name, f"{TRANSLATOR}/resolve/{TRANSLATOR_REVISION}/{name}")
                for name in TRANSLATOR_FILES)

    def fetch(item):
        path, url = item
        expected = ASSET_SIZES.get(url.rsplit("/", 1)[-1])
        if path.is_file() and (expected is None or path.stat().st_size == expected):
            return
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"Загрузка {path.name}", flush=True)
        with urlopen(url, timeout=90) as response, tmp.open("wb") as stream:
            length = expected or int(response.getheader("Content-Length") or 0)
            shutil.copyfileobj(response, stream, 1024 * 1024)
        if length and tmp.stat().st_size != length:
            raise OSError(f"Файл скачан не полностью: {path.name}")
        tmp.replace(path)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, urls))


def function_parts(fn):
    signature = fn.name + "(" + ast.unparse(fn.args) + ")"
    if fn.returns:
        signature += " -> " + ast.unparse(fn.returns)
    name = fn.name
    fn.name = "_"
    if ast.get_docstring(fn) is not None:
        fn.body.pop(0)
    return name, ast_key(fn), signature


def benchmark_keys(path):
    records = load_benchmark(path)
    if len(records) != 164 or len({row["task_id"] for row in records}) != 164:
        raise ValueError("Ожидается полный HumanEval-ru из 164 задач")
    prompts, names, code = set(), set(), set()
    for row in records:
        tree = ast.parse(row["prompt"] + row["canonical_solution"])
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == row["entry_point"])
        name, key, _ = function_parts(fn)
        names.add(name)
        code.add(key)
        for field in ("docstring", "instruction", "instruction_noexamples"):
            prompts.add(normalize(row[field]))
    return prompts, names, code


def screen(path, benchmark_names, benchmark_code):
    counts = Counter()
    accepted = []
    seen_prompts, seen_code = set(), set()
    for row in jsonl(path):
        counts["read"] += 1
        if row.get("lang") != "python":
            continue
        counts["python"] += 1
        prompt = EXAMPLES.split(row["problem"].strip(), maxsplit=1)[0].strip()
        if not 75 <= len(prompt) <= 1600 or FENCED_CODE.search(prompt):
            counts["prompt_shape"] += 1
            continue
        extracted, rejected = extract_function(row["solution"])
        if rejected:
            counts[rejected] += 1
            continue
        code, tree, fn = extracted
        name, function_key, signature = function_parts(fn)
        if name in benchmark_names or function_key in benchmark_code:
            counts["benchmark_overlap"] += 1
            continue
        imports = (node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)))
        modules = set()
        for node in imports:
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            else:
                modules.add((node.module or "").split(".")[0])
        if not modules <= sys.stdlib_module_names:
            counts["external_dependencies"] += 1
            continue
        prompt_key = normalize(prompt)
        if prompt_key in seen_prompts or function_key in seen_code:
            counts["duplicate"] += 1
            continue
        seen_prompts.add(prompt_key)
        seen_code.add(function_key)
        accepted.append({"id": f"magicoder-{row['raw_index']}-{row['index']}", "english": prompt,
                         "code": code, "signature": signature})
    counts["candidates"] = len(accepted)
    accepted.sort(key=lambda row: digest(row["id"]))
    return accepted, counts


def protect(text):
    snippets = []

    def replace(match):
        snippets.append(match.group(0))
        return f"ZXQ{len(snippets) - 1}QXZ"

    return INLINE.sub(replace, text), snippets


def unprotect(text, snippets):
    indices = [int(match[1]) for match in MARKER.finditer(text)]
    if sorted(indices) != list(range(len(snippets))):
        return ""
    return MARKER.sub(lambda match: snippets[int(match[1])], text).strip()


def translate(rows, model_dir, cache, batch_size):
    from transformers import MarianMTModel, MarianTokenizer
    import torch

    from trainer import cuda_device

    translated = {row["id"]: row for row in jsonl(cache)} if cache.exists() else {}
    pending = [row for row in rows
               if translated.get(row["id"], {}).get("source_key") != digest(row["english"])]
    print(f"Уже переведено: {len(rows) - len(pending)}. Осталось: {len(pending)}.", flush=True)
    if not pending:
        return translated
    tokenizer = MarianTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = MarianMTModel.from_pretrained(str(model_dir), local_files_only=True,
                                          dtype=torch.float16, weights_only=True).to(cuda_device())
    model.eval()
    # Length grouping limits padding within each GPU batch.
    pending.sort(key=lambda row: len(row["english"]))
    with cache.open("a", encoding="utf-8", newline="\n") as stream, torch.inference_mode():
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i + batch_size]
            texts, snippets = zip(*(protect(row["english"]) for row in batch))
            inputs = tokenizer(list(texts), return_tensors="pt", padding=True,
                               truncation=False).to(model.device)
            output = model.generate(**inputs, max_new_tokens=384, num_beams=1,
                                    forced_eos_token_id=None, renormalize_logits=True)
            ended = output.eq(tokenizer.eos_token_id).any(dim=1).tolist()
            russian = tokenizer.batch_decode(output, skip_special_tokens=True)
            for row, text, markers, has_end in zip(batch, russian, snippets, ended):
                result = {"id": row["id"], "source_key": digest(row["english"]),
                          "russian": unprotect(text, markers) if has_end else ""}
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                translated[row["id"]] = result
            stream.flush()
            if i == 0 or i // batch_size % 10 == 0 or i + batch_size >= len(pending):
                print(f"Перевод: {min(i + batch_size, len(pending))}/{len(pending)}", flush=True)
    return translated


def prepare(source, benchmark, model_dir, output, max_examples, batch_size):
    output.mkdir(parents=True, exist_ok=True)
    benchmark_prompts, benchmark_names, benchmark_code = benchmark_keys(benchmark)
    shortlisted, counts = screen(source, benchmark_names, benchmark_code)
    shortlist = shortlisted[:max_examples]
    print(f"После отбора: {len(shortlisted)}. Берём до {len(shortlist)} пар.", flush=True)
    cache = output / "translations.jsonl"
    translations = translate(shortlist, model_dir, cache, batch_size)
    seen = set(benchmark_prompts)
    train, valid = [], []
    for i, row in enumerate(shortlist):
        prompt = translations[row["id"]]["russian"]
        if not 40 <= len(prompt) <= 2600 or not CYRILLIC.search(prompt):
            counts["rejected_translation"] += 1
            continue
        key = normalize(prompt)
        if key in seen:
            counts["repeated_translation"] += 1
            continue
        seen.add(key)
        split = valid if int(digest(row["id"] + "-split")[:8], 16) % 20 == 0 else train
        split.append({"id": row["id"], "prompt": prompt, "code": row["code"],
                      "signature": row["signature"] if i % 2 else None})
    bpe = ByteBPE.fit(text for row in train for text in
                      (row["prompt"], row["code"], row["signature"] or ""))
    (output / "tokenizer.json").write_text(json.dumps(bpe.merges), encoding="utf-8")
    split_counts = {}
    for name, rows in (("train", train), ("valid", valid)):
        encoded = []
        for row in rows:
            example = bpe.example(row["prompt"], row["code"], row["signature"])
            if len(example["tokens"]) <= 513:
                encoded.append({**row, **example})
        split_counts[name] = {"accepted": len(encoded), "context_rejected": len(rows) - len(encoded),
                              "answer_tokens": sum(len(r["tokens"]) - r["answer"] for r in encoded)}
        write_jsonl(output / (name + ".jsonl"), encoded)
    manifest = {
        "source": SOURCE, "author": "Intelligent Software Engineering (iSE)", "license": "MIT",
        "source_revision": REVISION, "source_sha256": file_hash(source),
        "translator": TRANSLATOR, "translator_revision": TRANSLATOR_REVISION,
        "translator_license": "Apache-2.0",
        "translator_weights_sha256": file_hash(model_dir / "pytorch_model.bin"),
        "benchmark": BENCHMARK, "benchmark_revision": BENCHMARK_REVISION,
        "benchmark_license": "MIT", "benchmark_sha256": file_hash(benchmark),
        "changes": "Extracted short Python functions; translated prompts locally; removed duplicates; "
                   "created deterministic split; fitted BPE on training rows only.",
        "screen": dict(counts), "translations_requested": len(shortlist), "counts": split_counts,
        "min_train": MIN_TRAIN, "vocab": bpe.vocab,
        "ready_for_training": split_counts["train"]["accepted"] >= MIN_TRAIN
                              and split_counts["valid"]["accepted"] > 0,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "benchmark", "model-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 256 or args.max_examples < 1:
        parser.error("Нужны положительное число примеров и размер партии от 1 до 256")
    if args.download:
        download_assets(args.source, args.model_dir, args.benchmark)
    result = prepare(args.source, args.benchmark, args.model_dir, args.out,
                     args.max_examples, args.batch_size)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if result["ready_for_training"] else 2)
