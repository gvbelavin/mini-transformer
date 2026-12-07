"""Local CUDA training, evaluation loss and atomic checkpoints."""

from dataclasses import asdict
import gc
import json
import math
import os
import time

import torch

from data import file_hash
from model import AdamW, Config, Transformer, cross_entropy
from tokenizer import ByteBPE, CODE, EOS, PAD


ORDER_CONTRAST_SCALE = 8.0


def cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Требуется PyTorch с CUDA и драйвер NVIDIA.")
    return torch.device("cuda:0")


def active_clock():
    if os.name != "nt":
        return time.monotonic

    import ctypes
    from ctypes import wintypes

    query = ctypes.WinDLL("kernel32", use_last_error=True).QueryUnbiasedInterruptTime
    query.argtypes = [ctypes.POINTER(ctypes.c_ulonglong)]
    query.restype = wintypes.BOOL
    ticks = ctypes.c_ulonglong()

    def seconds():
        if not query(ctypes.byref(ticks)):
            raise ctypes.WinError(ctypes.get_last_error())
        return ticks.value / 10_000_000

    return seconds


def batches(rows, width, offset=0):
    for i in range(offset, len(rows), width):
        yield rows[i:i + width]


def encode_batch(rows, context, device):
    length = max(len(row["tokens"]) - 1 for row in rows)
    if length > context:
        raise ValueError(f"Пример длиной {length} превышает контекст {context}")
    width = min(context, math.ceil(length / 8) * 8)
    inputs, targets, count = [], [], 0
    for row in rows:
        tokens, answer = row["tokens"], row["answer"]
        padding = width - len(tokens) + 1
        inputs.append(tokens[:-1] + [PAD] * padding)
        targets.append([-1] * (answer - 1) + tokens[answer:] + [-1] * padding)
        count += len(tokens) - answer
    return (torch.tensor(inputs, dtype=torch.long, device=device),
            torch.tensor(targets, dtype=torch.long, device=device), count)


def priority_weights(rows, targets):
    if not any(row.get("priority_tokens") for row in rows):
        return None, 0
    weights = [[1.] * targets.shape[1] for _ in rows]
    extra = 0
    for row, row_weights in zip(rows, weights):
        offsets = row.get("priority_tokens", ())
        if not offsets:
            continue
        weight = row["priority_token_weight"]
        answer = row["answer"]
        for offset in offsets:
            if not 0 <= offset < len(row["tokens"]) - answer - 1:
                raise ValueError("Вес токена задан вне ответа")
            row_weights[answer - 1 + offset] = weight
        extra += len(offsets) * (weight - 1)
    return torch.tensor(weights, device=targets.device), extra


def add_order_contrast(logits, targets, gradient, rows):
    examples, positions, wrong_tokens = [], [], []
    for i, row in enumerate(rows):
        if "order_contrast" not in row:
            continue
        offset, wrong = row["order_contrast"]
        answer = row["answer"]
        if (not 0 <= offset < len(row["tokens"]) - answer - 1
                or not 0 <= wrong < logits.size(-1) or wrong == row["tokens"][answer + offset]):
            raise ValueError("Некорректный токен противоположного порядка")
        examples.append(i)
        positions.append(answer - 1 + offset)
        wrong_tokens.append(wrong)
    if not examples:
        return None
    examples, positions, wrong = torch.tensor(
        [examples, positions, wrong_tokens], dtype=torch.long, device=logits.device)
    correct = targets[examples, positions]
    difference = logits[examples, positions, wrong] - logits[examples, positions, correct]
    slope = difference.sigmoid() * ORDER_CONTRAST_SCALE
    gradient[examples, positions, wrong] += slope
    gradient[examples, positions, correct] -= slope
    return torch.nn.functional.softplus(difference).sum() * ORDER_CONTRAST_SCALE


class Shuffler:
    def __init__(self, rows, seed, epoch=0, offset=0, *, paired_batches=False):
        self.rows, self.seed, self.epoch, self.offset = rows, seed, epoch, offset
        self.paired_batches = paired_batches
        if paired_batches:
            pairs = {}
            self.single_indices = []
            for i, row in enumerate(rows):
                if "order_contrast" in row:
                    pairs.setdefault(row["pair"], []).append(i)
                else:
                    self.single_indices.append(i)
            if not pairs or any(len(indices) != 2 for indices in pairs.values()):
                raise ValueError("Для парного режима нужны полные пары из двух учебных примеров")
            self.pair_indices = list(pairs.values())
            if offset % 2 and offset != len(rows):
                raise ValueError("Позиция сохранения делит парную группу")
        self.order = self.permutation()

    def permutation(self):
        generator = torch.Generator(device="cpu").manual_seed(self.seed + self.epoch)
        if not self.paired_batches:
            return torch.randperm(len(self.rows), generator=generator).tolist()
        single_order = torch.randperm(len(self.single_indices), generator=generator).tolist()
        singles = [self.single_indices[i] for i in single_order]
        even_length = 2 * (len(singles) // 2)
        groups = self.pair_indices + [singles[i:i + 2] for i in range(0, even_length, 2)]
        group_order = torch.randperm(len(groups), generator=generator).tolist()
        return [index for group in group_order for index in groups[group]] + singles[even_length:]

    def next(self, size):
        if self.offset == len(self.rows):
            self.epoch += 1
            self.offset = 0
            self.order = self.permutation()
        end = min(len(self.rows), self.offset + size)
        batch = [self.rows[i] for i in self.order[self.offset:end]]
        self.offset = end
        return batch


@torch.no_grad()
def update(model, optimizer, sampler, batch_size, accumulation):
    total = torch.zeros((), device=model.params.device)
    count = 0
    input_tokens = 0
    group_size = 2 if sampler.paired_batches else batch_size
    if batch_size * accumulation % group_size:
        raise ValueError("Бюджет обновления должен вмещать целые парные группы")
    for _ in range(batch_size * accumulation // group_size):
        group = sampler.next(group_size)
        for rows in batches(group, batch_size):
            inputs, targets, num_tokens = encode_batch(rows, model.config.context, model.params.device)
            weights, extra = priority_weights(rows, targets)
            logits = model.forward(inputs, cache=True)
            loss, grad = cross_entropy(logits, targets, gradient=True, weights=weights)
            contrast = add_order_contrast(logits, targets, grad, rows)
            if contrast is not None:
                loss.add_(contrast)
            model.backward(grad)
            total.add_(loss)
            count += num_tokens + extra
            input_tokens += sum(len(row["tokens"]) - 1 for row in rows)
    optimizer.step(count)
    return total.item() / count, input_tokens


@torch.no_grad()
def validation_loss(model, rows, batch_size):
    total = torch.zeros((), device=model.params.device)
    count = 0
    for batch in batches(rows, batch_size):
        x, y, num_tokens = encode_batch(batch, model.config.context, model.params.device)
        total.add_(cross_entropy(model.forward(x), y))
        count += num_tokens
    return total.item() / count


@torch.no_grad()
def generate(model, tokenizer, description, signature=None, max_new=256):
    prefix = tokenizer.prompt(description, signature)
    available = model.config.context - len(prefix) + 1
    if available < 1:
        raise ValueError("Описание и сигнатура не помещаются в контекст модели")
    output = []
    terminated = False
    ids = torch.empty((1, model.config.context), device=model.params.device, dtype=torch.long)
    ids[0, :len(prefix)] = torch.tensor(prefix, device=ids.device)
    for step in range(min(available, max_new)):
        length = len(prefix) + step
        logits = model.forward(ids[:, :length], last_only=True)[0, 0]
        logits[PAD] = logits[CODE] = -torch.inf
        token = logits.argmax().item()
        if token == EOS:
            terminated = True
            break
        output.append(token)
        if length < model.config.context:
            ids[0, length] = token
    return tokenizer.decode(output), terminated


def export_state(model, tokenizer, optimizer, **run_state):
    return {
        "version": 1, "config": asdict(model.config), "merges": tokenizer.merges,
        "weights": {k: v.cpu() for k, v in model.params.values.items()},
        "optimizer": {
            "step": optimizer.step_number, "lr": optimizer.lr,
            "first": {k: v.cpu() for k, v in optimizer.first.items()},
            "second": {k: v.cpu() for k, v in optimizer.second.items()},
        },
        "run": run_state,
    }


def save(path, state):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def read_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != 1:
        raise ValueError("Версия файла модели не поддерживается")
    return state


def load_model(state, device):
    model = Transformer(Config(**state["config"]), device)
    for name, value in state["weights"].items():
        model.params.values[name].copy_(value)
    return model, ByteBPE(state["merges"]), state


def restore(path, device):
    return load_model(read_state(path), device)


def restore_optimizer(model, state):
    optimizer = AdamW(model.params, state["lr"])
    optimizer.step_number = state["step"]
    for name in model.params.values:
        optimizer.first[name].copy_(state["first"][name])
        optimizer.second[name].copy_(state["second"][name])
    return optimizer


def probe(model, rows, batch_size, accumulation):
    """Measure disposable updates using the production batch shape."""
    optimizer = AdamW(model.params)
    longest = sorted(rows, key=lambda row: len(row["tokens"]), reverse=True)[:8]
    sampler = Shuffler(longest, 0)
    update(model, optimizer, sampler, batch_size, accumulation)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    count = 0
    for _ in range(3):
        _, consumed = update(model, optimizer, sampler, batch_size, accumulation)
        count += consumed
    torch.cuda.synchronize()
    return {"tokens_per_second": round(count / (time.perf_counter() - start), 1),
            "peak_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "batch_size": batch_size, "accumulation": accumulation}


def gpu_probe(config, rows, device, seed):
    for batch_size, accumulation in ((2, 8), (1, 16)):
        try:
            torch.manual_seed(seed)
            return probe(Transformer(config, device), rows, batch_size, accumulation)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
        gc.collect()
        torch.cuda.empty_cache()


def pair_validation_metrics(rows, passed):
    pairs = {}
    previous_total = previous_passes = 0
    for row, correct in zip(rows, passed):
        group = row.get("validation_group")
        if group == "previous":
            previous_total += 1
            previous_passes += correct
        elif group in {"order_pairs", "diverse_pair_validation"}:
            pairs.setdefault((group, row["pair"]), []).append(correct)
    fresh_pairs = sum(group == "diverse_pair_validation" for group, _ in pairs)
    if not previous_total or not fresh_pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("Нужны прежние задачи и проверочные пары из двух заданий")
    return {"previous_passes": previous_passes, "previous_total": previous_total,
            "fresh_pair_passes": sum(all(pair) for (group, _), pair in pairs.items()
                                     if group == "diverse_pair_validation"),
            "fresh_pair_total": fresh_pairs, "pair_passes": sum(all(pair) for pair in pairs.values()),
            "pair_total": len(pairs)}


def paired_score(metrics):
    return (metrics["fresh_pair_passes"], metrics["pair_passes"], metrics["valid_passes"])


def run_training(directory, prepared, tokenizer, train, valid, *, hours, seed, resume,
                 warm_start=None, functional_validation=False, config=None, fixed_steps=None,
                 learning_rate=None, progress_every=0, validate_every=0, paired_validation=False,
                 paired_batches=False):
    if not train or not valid:
        raise ValueError("Нужны непустые тренировочная и валидационная выборки")
    if functional_validation and not all(row.get("cases") for row in valid):
        raise ValueError("У каждой валидационной задачи должны быть функциональные тесты")
    if paired_validation:
        if not functional_validation:
            raise ValueError("Парный критерий требует функциональной валидации")
        pair_validation_metrics(valid, [False] * len(valid))
    directory.mkdir(parents=True, exist_ok=True)
    dataset = {name: file_hash(prepared / name)
               for name in ("manifest.json", "train.jsonl", "valid.jsonl", "tokenizer.json")}
    latest, best, initial = (directory / (name + ".pt") for name in ("latest", "best", "initial"))
    device = cuda_device()
    previous_seconds, stale = 0., 0
    tokens_seen = 0
    parent = None
    best_passes = None
    best_pair_score = None
    previous_floor = None

    def functional_log():
        from compare_practice import generations
        from functional import grade

        outputs = generations(model, tokenizer, valid, max_new=128)
        passed = [grade(code, row) for row, (code, _) in zip(valid, outputs)]
        metrics = {"valid_passes": sum(passed), "valid_total": len(valid)}
        if paired_validation:
            metrics.update(pair_validation_metrics(valid, passed))
        return metrics

    if resume:
        path = next((path for path in (latest, best, initial) if path.exists()), latest)
        state = read_state(path)
        repair_latest = path != latest
        if path == latest and best.exists():
            saved_best = read_state(best)
            if saved_best["optimizer"]["step"] > state["optimizer"]["step"]:
                # The last write may have stopped between saving best and latest.
                state = saved_best
                repair_latest = True
            del saved_best
        run = state["run"]
        if config is not None and state["config"] != asdict(config):
            raise ValueError("Конфигурация не соответствует контрольной точке")
        saved_steps = run.get("fixed_steps")
        if fixed_steps is not None and saved_steps != fixed_steps:
            raise ValueError("При возобновлении требуется тот же бюджет шагов")
        fixed_steps = saved_steps
        tokens_seen = run.get("tokens_seen", 0)
        benchmark = run.get("probe")
        parent = run.get("warm_start")
        if run.get("functional_validation", False) != functional_validation:
            raise ValueError("При возобновлении требуется тот же критерий выбора весов")
        if run.get("paired_validation", False) != paired_validation:
            raise ValueError("При возобновлении требуется тот же парный критерий")
        if run.get("paired_batches", False) != paired_batches:
            raise ValueError("При возобновлении требуется тот же режим парной подачи")
        best_passes = run.get("best_passes")
        best_pair_score = run.get("best_pair_score")
        previous_floor = run.get("previous_floor")
        if run["dataset"] != dataset:
            raise ValueError("Подготовленные данные изменились с момента сохранения")
        if not best.exists():
            save(best, state)
        if repair_latest:
            save(latest, state)
        model, tokenizer, _ = load_model(state, device)
        seed, batch_size, accumulation = run["seed"], run["batch_size"], run["accumulation"]
        previous_seconds, stale, best_loss = run["elapsed"], run["stale"], run["best_loss"]
        sampler = Shuffler(train, seed, run["epoch"], run["offset"], paired_batches=paired_batches)
        if learning_rate is not None and learning_rate != state["optimizer"]["lr"]:
            raise ValueError("При возобновлении требуется прежняя скорость обучения")
        optimizer = restore_optimizer(model, state["optimizer"])
        del state
    else:
        if any(path.exists() for path in (latest, best, initial)):
            raise ValueError("Укажите другой каталог запуска или используйте --resume")
        config = config or Config(vocab=tokenizer.vocab)
        benchmark = gpu_probe(config, train, device, seed)
        print(json.dumps({"probe": benchmark}), flush=True)
        batch_size, accumulation = benchmark["batch_size"], benchmark["accumulation"]
        torch.manual_seed(seed)
        if warm_start:
            previous = read_state(warm_start)
            if previous["config"] != asdict(config) or previous["merges"] != tokenizer.merges:
                raise ValueError("Для --warm-start нужны та же конфигурация и тот же словарь")
            model, _, _ = load_model(previous, device)
            parent = {"sha256": file_hash(warm_start), "step": previous["optimizer"]["step"]}
            del previous
        else:
            model = Transformer(config, device)
        sampler = Shuffler(train, seed, paired_batches=paired_batches)
        optimizer = AdamW(model.params, lr=learning_rate if learning_rate is not None else 3e-4)
        best_loss = validation_loss(model, valid, batch_size)
        metrics = functional_log() if functional_validation else {}
        best_passes = metrics.get("valid_passes")
        if paired_validation:
            best_pair_score = paired_score(metrics)
            previous_floor = metrics["previous_passes"]
    clock = active_clock()
    started = clock()
    elapsed = lambda: previous_seconds + clock() - started

    def checkpoint():
        return export_state(model, tokenizer, optimizer, dataset=dataset, seed=seed,
                            batch_size=batch_size, accumulation=accumulation, elapsed=elapsed(),
                            epoch=sampler.epoch, offset=sampler.offset, stale=stale,
                            best_loss=best_loss, warm_start=parent, best_passes=best_passes,
                            functional_validation=functional_validation,
                            paired_validation=paired_validation, best_pair_score=best_pair_score,
                            previous_floor=previous_floor, paired_batches=paired_batches,
                            fixed_steps=fixed_steps, tokens_seen=tokens_seen, probe=benchmark)

    def log(values):
        line = json.dumps(values)
        print(line, flush=True)
        with (directory / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    if not resume:
        state = checkpoint()
        for path in (initial, best, latest):
            save(path, state)
        del state
        log({"step": 0, "valid_loss": best_loss, "elapsed": elapsed(), "tokens_seen": tokens_seen,
             **metrics})
    last_check = elapsed()
    last_epoch = sampler.epoch
    seconds = hours * 3600
    loss = None
    try:
        while elapsed() < seconds and (optimizer.step_number < fixed_steps
                                      if fixed_steps is not None else stale < 3):
            loss, consumed = update(model, optimizer, sampler, batch_size, accumulation)
            tokens_seen += consumed
            if progress_every and optimizer.step_number % progress_every == 0:
                print(json.dumps({"progress_step": optimizer.step_number, "train_loss": loss,
                                  "tokens_seen": tokens_seen, "elapsed": elapsed()}), flush=True)
            reached_step_budget = fixed_steps is not None and optimizer.step_number == fixed_steps
            reached_validation_step = validate_every and optimizer.step_number % validate_every == 0
            if (sampler.epoch > last_epoch or elapsed() - last_check >= 900
                    or elapsed() >= seconds or reached_step_budget or reached_validation_step):
                current = validation_loss(model, valid, batch_size)
                metrics = functional_log() if functional_validation else {}
                passes = metrics.get("valid_passes")
                improved = passes > best_passes if functional_validation else current < best_loss
                if paired_validation:
                    improved = (metrics["previous_passes"] >= previous_floor
                                and paired_score(metrics) > best_pair_score)
                if improved:
                    best_loss = current
                    best_passes = passes
                    if paired_validation:
                        best_pair_score = paired_score(metrics)
                    stale = 0
                else:
                    stale += 1
                last_check = elapsed()
                last_epoch = sampler.epoch
                state = checkpoint()
                if improved:
                    save(best, state)
                save(latest, state)
                del state
                log({"step": optimizer.step_number, "train_loss": loss, "valid_loss": current,
                     "elapsed": elapsed(), "checks_without_improvement": stale, "tokens_seen": tokens_seen,
                     **metrics})
    except KeyboardInterrupt:
        print("Прервано. Возобновление продолжит с последней целой точки сохранения.", flush=True)
        return 130
    return 0
