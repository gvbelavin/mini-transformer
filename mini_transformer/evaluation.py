"""Compare checkpoints on held-out data and optionally run isolated unit tests."""

import ast
from collections import defaultdict
import json
import secrets
import subprocess
import uuid

from data import file_hash, load_benchmark
from trainer import cuda_device, generate, restore, validation_loss


HARNESS = """
import contextlib
import json
import os
import sys

request = json.load(sys.stdin)
solution, tests = {}, {}
stdout = sys.stdout
try:
    with open(os.devnull, 'w') as discard, contextlib.redirect_stdout(discard):
        exec(request['context'], tests)
        exec(request['context'], solution)
        exec(request['code'], solution)
        exec(request['tests'], tests)
        tests['check'](solution[request['entry_point']])
except BaseException:
    sys.exit(1)
stdout.write(request['marker'] + '\\n')
"""


def has_function(code, name=None):
    try:
        tree = ast.parse(code)
        compile(tree, "<generated>", "exec")
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, ast.FunctionDef) and (name is None or node.name == name)
               for node in tree.body)


def benchmark_context(task):
    tree = ast.parse(task["prompt"])
    return "\n".join(ast.unparse(node) for node in tree.body
                     if not (isinstance(node, ast.FunctionDef)
                             and node.name == task["entry_point"]))


def docker_check(image, request):
    name = "mini-transformer-" + uuid.uuid4().hex
    marker = secrets.token_hex(24)
    command = [
        "docker", "run", "--pull", "never", "--rm", "--name", name,
        "--network", "none", "--read-only", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "32",
        "--memory", "128m", "--cpus", "0.5", "--user", "65534:65534",
        "--log-driver", "none", "--entrypoint", "python",
        "-i", image, "-IB", "-c", HARNESS,
    ]
    try:
        result = subprocess.run(command, input=json.dumps({**request, "marker": marker}),
                                text=True, encoding="utf-8", errors="replace",
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=12, check=False)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                       timeout=10, check=False)
        return False
    if result.returncode == 125:
        raise RuntimeError("Docker не смог создать изолированный контейнер")
    return result.returncode == 0 and result.stdout.splitlines()[-1:] == [marker]


def docker_image(reference):
    inspected = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", reference],
                               capture_output=True, text=True, timeout=15, check=False)
    if inspected.returncode:
        raise RuntimeError("Требуется запущенный Docker и локальный образ Python")
    image = inspected.stdout.strip()
    request = {"context": "", "code": "def f(): return 42", "entry_point": "f",
               "tests": "def check(fn): assert fn() == 42"}
    if not docker_check(image, request):
        raise RuntimeError("Пробная проверка в изолированном контейнере не прошла")
    return image


def score(checkpoint, rows, tasks, image):
    model, tokenizer, state = restore(checkpoint, cuda_device())
    valid_loss = validation_loss(model, rows, 1)
    syntax_valid, syntax_functions, ended = 0, 0, 0
    examples = []
    groups = defaultdict(lambda: {"examples_evaluated": 0, "syntax_valid": 0,
                                  "contains_function": 0})
    for row in rows:
        group = groups[row["source"]] if "source" in row else None
        if group is not None:
            group["examples_evaluated"] += 1
        try:
            code, terminated = generate(model, tokenizer, row["prompt"], row["signature"])
        except (UnicodeDecodeError, ValueError):
            continue
        ended += int(terminated)
        try:
            compile(code, "<generated>", "exec")
            syntax_valid += bool(code.strip())
            if group is not None:
                group["syntax_valid"] += bool(code.strip())
        except (SyntaxError, ValueError):
            pass
        if has_function(code):
            syntax_functions += 1
            if group is not None:
                group["contains_function"] += 1
            if len(examples) < 5:
                examples.append({"prompt": row["prompt"], "signature": row["signature"],
                                 "code": code, "terminated": terminated})
    result = {"step": state["optimizer"]["step"], "valid_loss": valid_loss,
              "examples_evaluated": len(rows), "syntax_valid": syntax_valid,
              "syntax_valid_rate": syntax_valid / len(rows), "contains_function": syntax_functions,
              "ended_at_eos": ended, "examples": examples}
    if groups:
        result["sources"] = dict(groups)
    if image:
        passed = 0
        for task in tasks:
            try:
                code, _ = generate(model, tokenizer, task["docstring"], task["signature"])
            except (UnicodeDecodeError, ValueError):
                continue
            entry = task["entry_point"]
            if has_function(code, entry) and docker_check(image, {
                "context": benchmark_context(task),
                "code": code, "tests": task["test"], "entry_point": entry,
            }):
                passed += 1
        result["humaneval_ru"] = {"passed": passed, "total": len(tasks), "pass_at_1": passed / len(tasks)}
    return result


def evaluate(directory, rows, benchmark, manifest, report, image_reference=None):
    if not rows:
        raise ValueError("Нет отложенных примеров для сравнения")
    image = docker_image(image_reference) if image_reference else None
    tasks = None
    if image:
        if file_hash(benchmark) != manifest["benchmark_sha256"]:
            raise ValueError("HumanEval-ru отличается от набора, с которым сверялись данные")
        tasks = load_benchmark(benchmark)
    result = {name: score(directory / (name + ".pt"), rows, tasks, image)
              for name in ("initial", "best")}
    if not image:
        result["humaneval_ru"] = {"status": "skipped", "reason": "isolated_runner_not_enabled"}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
