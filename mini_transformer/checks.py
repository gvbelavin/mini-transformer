"""Reproduce the math, CUDA, overfit and checkpoint acceptance checks."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from data import candidate
from model import AdamW, Config, Transformer, cross_entropy
from tokenizer import ByteBPE, CODE, EOS
from trainer import (Shuffler, cuda_device, encode_batch, export_state, generate,
                     gpu_probe, restore, restore_optimizer, save, update, validation_loss)


def reference(p, cfg, ids):
    def norm(x, name):
        return F.layer_norm(x, (cfg.width,), p[name + ".scale"], p[name + ".bias"])

    def linear(x, name):
        return F.linear(x, p[name + ".weight"].T, p.get(name + ".bias"))

    batch, steps = ids.shape
    x = F.embedding(ids, p["tokens"]) + p["positions"][:steps]
    for i in range(cfg.layers):
        name = f"blocks.{i}"
        q, k, v = (t.reshape(batch, steps, cfg.heads, -1).transpose(1, 2) for t in
                   linear(norm(x, name + ".norm1"), name + ".attention.qkv").chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + linear(y.transpose(1, 2).reshape(batch, steps, -1), name + ".attention.proj")
        x = x + linear(F.silu(linear(norm(x, name + ".norm2"), name + ".expand")),
                       name + ".contract")
    return linear(norm(x, "norm"), "output")


def math_check(device):
    cfg = Config(vocab=17, context=8, width=8, layers=2, heads=2)
    model = Transformer(cfg, device, torch.float64)
    ids = torch.tensor([[3, 5, 5, 2, 1], [1, 2, 5, 0, 0]], device=device)
    targets = torch.tensor([[-1, -1, 2, 1, 6], [-1, 5, 0, -1, -1]], device=device)
    actual = model.forward(ids, cache=True)
    actual_loss, grad = cross_entropy(actual, targets, gradient=True)
    model.backward(grad)
    reference_params = {name: value.clone().requires_grad_()
                        for name, value in model.params.values.items()}
    expected = reference(reference_params, cfg, ids)
    expected_loss = F.cross_entropy(expected.flatten(0, 1), targets.flatten(),
                                    ignore_index=-1, reduction="sum")
    expected_loss.backward()
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-8, atol=1e-10)
    for name, value in reference_params.items():
        torch.testing.assert_close(model.params.grads[name], value.grad, rtol=1e-8, atol=1e-10)
    changed = ids.clone()
    changed[:, 3:] = 16
    torch.testing.assert_close(model.forward(changed)[:, :3], actual[:, :3], rtol=0, atol=0)


def data_check(device):
    sample = "Сложи числа 🙂\r\n\n\tif x:\n        return x + 1\n"
    bpe = ByteBPE.fit([sample] * 4)
    assert bpe.decode(bpe.encode(sample)) == sample
    assert ByteBPE.fit([sample] * 4).merges == bpe.merges
    example = bpe.example("Сложи", "def f():\n    return 1\n", "f()")
    assert example["tokens"][example["answer"] - 1] == CODE
    shorter = bpe.example("Верни", "def f(): return 1")
    _, y, n = encode_batch([example, shorter], 128, device)
    assert y[0, :example["answer"] - 1].eq(-1).all().item()
    assert y[1, len(shorter["tokens"]) - 2].item() == EOS
    assert y[1, len(shorter["tokens"]) - 1:].eq(-1).all().item()
    assert y.ge(0).sum().item() == n
    row = {"id": "test", "language": "ru", "type": "coding", "programming_language": "Python",
           "messages": [{"role": "user", "content": "Верни исходное число"},
                        {"role": "assistant", "content":
                         "Вот функция.\n" + chr(96) * 3 + "python\n"
                         "def f(x):\n    return x\n" + chr(96) * 3 + "\nГотово."}]}
    assert candidate(row)[0]["code"] == "def f(x):\n    return x\n"
    row["messages"][1]["content"] = "def f():\n break"
    assert candidate(row)[1] == "syntax"


def optimizer_check(device):
    model = Transformer(Config(vocab=12, context=4, width=4, layers=1, heads=2),
                        device, torch.float64)
    reference_params = {k: v.clone().requires_grad_() for k, v in model.params.values.items()}
    groups = [{"params": [v for v in reference_params.values() if v.ndim >= 2], "weight_decay": 0.1},
              {"params": [v for v in reference_params.values() if v.ndim < 2], "weight_decay": 0.}]
    reference_optimizer = torch.optim.AdamW(groups, lr=3e-4, foreach=False)
    optimizer = AdamW(model.params)
    for _ in range(3):
        for key, grad in model.params.grads.items():
            grad.normal_()
            reference_params[key].grad = grad.clone() / 4
        torch.nn.utils.clip_grad_norm_(list(reference_params.values()), 1)
        reference_optimizer.step()
        optimizer.step(4)
    for key, value in model.params.values.items():
        torch.testing.assert_close(value, reference_params[key], rtol=1e-12, atol=1e-12)


def overfit(directory, device):
    directory.mkdir(parents=True, exist_ok=True)
    operations = [
        ("удвой", "x * 2"), ("утрой", "x * 3"), ("возведи в квадрат", "x ** 2"),
        ("возведи в куб", "x ** 3"), ("прибавь единицу", "x + 1"),
        ("вычти единицу", "x - 1"), ("смени знак", "-x"), ("верни модуль", "abs(x)"),
        ("верни как есть", "x"), ("проверь чётность", "x % 2 == 0"),
        ("проверь нечётность", "x % 2 != 0"), ("проверь что положительное", "x > 0"),
        ("проверь что отрицательное", "x < 0"), ("проверь что ноль", "x == 0"),
        ("верни остаток от деления на пять", "x % 5"),
        ("раздели на два нацело", "x // 2"),
    ]
    examples = [(f"{task.capitalize()} число.", f"def solve(x):\n    return {expr}\n")
                for task, expr in operations]
    tokenizer = ByteBPE.fit((t for pair in examples for t in pair), vocab=512)
    rows = [tokenizer.example(prompt, code) for prompt, code in examples]
    model = Transformer(Config(tokenizer.vocab, 128, 64, 2, 4), device)
    optimizer = AdamW(model.params, lr=0.003)
    sampler = Shuffler(rows, seed=7)
    initial = validation_loss(model, rows, 4)
    for _ in range(13):
        update(model, optimizer, sampler, batch_size=4, accumulation=1)
    path = directory / "debug-checkpoint.pt"
    save(path, export_state(model, tokenizer, optimizer, seed=sampler.seed,
                            epoch=sampler.epoch, offset=sampler.offset))
    restored, restored_tokenizer, state = restore(path, device)
    restored_optimizer = restore_optimizer(restored, state["optimizer"])
    restored_sampler = Shuffler(rows, **state["run"])
    assert restored_tokenizer.merges == tokenizer.merges
    assert restored_optimizer.step_number == optimizer.step_number
    assert optimizer.step_number == 13 and sampler.offset == 4
    for key, value in model.params.values.items():
        torch.testing.assert_close(value, restored.params.values[key], rtol=0, atol=0)
        torch.testing.assert_close(optimizer.first[key], restored_optimizer.first[key], rtol=0, atol=0)
        torch.testing.assert_close(optimizer.second[key], restored_optimizer.second[key], rtol=0, atol=0)
    update(model, optimizer, sampler, batch_size=4, accumulation=1)
    update(restored, restored_optimizer, restored_sampler, batch_size=4, accumulation=1)
    for key, value in model.params.values.items():
        torch.testing.assert_close(value, restored.params.values[key], rtol=1e-5, atol=3e-8)
    del restored, restored_optimizer
    exact = 0
    for step in range(15, 601):
        update(model, optimizer, sampler, batch_size=4, accumulation=1)
        if step % 50 == 0:
            exact = 0
            for prompt, expected in examples:
                try:
                    answer, ended = generate(model, tokenizer, prompt, max_new=40)
                except UnicodeDecodeError:
                    continue
                exact += answer == expected and ended
            print(f"overfit step {step}: {exact}/16", flush=True)
            if exact == len(examples):
                break
    result = {"initial_loss": initial, "final_loss": validation_loss(model, rows, 4),
              "exact": exact, "total": len(examples), "steps": step}
    if exact != len(examples):
        raise AssertionError(result)
    save(directory / "demo.pt", export_state(model, tokenizer, optimizer,
                                            purpose="memorized_training_examples"))
    result["examples"] = [{"prompt": examples[i][0],
                           "code": generate(model, tokenizer, examples[i][0], max_new=40)[0]}
                          for i in (0, 3, 10)]
    return result


def main(directory, *, cpu=False):
    torch.manual_seed(42)
    device = torch.device("cpu") if cpu else cuda_device()
    math_check(device)
    data_check(device)
    optimizer_check(device)
    print("Forward, gradients, causal mask, AdamW, BPE and data filters: passed", flush=True)
    if cpu:
        return
    result = overfit(directory, device)
    print(json.dumps({"overfit_and_resume": result}), flush=True)
    torch.cuda.empty_cache()
    rows = [{"tokens": [10] * 256 + [CODE] + [10] * 255 + [EOS], "answer": 257}] * 8
    probe = gpu_probe(Config(), rows, device, seed=42)
    print(json.dumps({"production_shape_cuda_probe": probe}), flush=True)
    (directory / "checks.json").write_text(json.dumps({"overfit_and_resume": result,
                                                     "production_shape_cuda_probe": probe},
                                                     indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Run the math and data checks on CPU")
    parser.add_argument("--out", type=Path, help="Output directory for the full CUDA checks")
    args = parser.parse_args()
    if not args.cpu and args.out is None:
        parser.error("--out is required for the CUDA checks")
    main(args.out, cpu=args.cpu)
