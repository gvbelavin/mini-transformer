"""Commands for preparing, training, generating and evaluating the model."""

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from data import download, load_prepared, prepare


def parser():
    root = argparse.ArgumentParser(description="Собственный мини-трансформер для Python")
    commands = root.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("prepare", help="Подготовить открытый датасет")
    dataset.add_argument("--source", type=Path, required=True)
    dataset.add_argument("--benchmark", type=Path, required=True)
    dataset.add_argument("--out", type=Path, required=True)
    dataset.add_argument("--download", action="store_true")
    training = commands.add_parser("train", help="Обучить модель на CUDA")
    training.add_argument("--prepared", type=Path, required=True)
    training.add_argument("--run", type=Path, required=True)
    training.add_argument("--hours", type=float, default=8.)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--model-size", choices=("small", "wide", "large"),
                          help="Ширина 256, 384 или 512 при контексте 512")
    training.add_argument("--layers", type=int, help="Число блоков трансформера")
    training.add_argument("--steps", type=int,
                          help="Фиксированное число обновлений, без ранней остановки")
    training.add_argument("--lr", type=float, help="Скорость обучения для нового запуска")
    training.add_argument("--progress-every", type=int, default=0,
                          help="Печатать ход обучения через указанное число шагов")
    training.add_argument("--validate-every", type=int, default=0,
                          help="Дополнительно проверять качество через указанное число шагов")
    training.add_argument("--functional-validation", action="store_true",
                          help="Выбирать веса по числу пройденных наборов тестов")
    training.add_argument("--paired-validation", action="store_true",
                          help="Выбирать веса по парным тестам с сохранением прежней валидации")
    training.add_argument("--paired-batches", action="store_true",
                          help="Обрабатывать оба порядка в одном обновлении весов")
    initialization = training.add_mutually_exclusive_group()
    initialization.add_argument("--resume", action="store_true")
    initialization.add_argument("--warm-start", type=Path,
                                help="Начать новый запуск с весов и тем же токенизатором")
    inference = commands.add_parser("generate", help="Сгенерировать функцию")
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--prompt", required=True)
    inference.add_argument("--signature")
    inference.add_argument("--max-new-tokens", type=int, default=256)
    export = commands.add_parser("export", help="Сохранить веса для генерации")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    growth = commands.add_parser("grow-depth", help="Добавить блоки с тождественным проходом")
    growth.add_argument("--checkpoint", type=Path, required=True)
    growth.add_argument("--out", type=Path, required=True)
    growth.add_argument("--layers", type=int, required=True)
    growth.add_argument("--seed", type=int, default=42)
    evaluation = commands.add_parser("evaluate", help="Сравнить первую и лучшую точки обучения")
    evaluation.add_argument("--prepared", type=Path, required=True)
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--report", type=Path, required=True)
    evaluation.add_argument("--benchmark", type=Path)
    evaluation.add_argument("--docker-image", help="Локальный образ Python для HumanEval-ru")
    return root


def main(args):
    if args.command == "prepare":
        if args.download:
            download(args.source, args.benchmark)
        manifest = prepare(args.source, args.benchmark, args.out)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        if not manifest["ready_for_training"]:
            print("Ночной запуск отложен: требуется >= 1000 тренировочных пар "
                  "и непустая выборка для валидации.", file=sys.stderr)
            return 2
        return 0
    if args.command == "train":
        if not 0 < args.hours <= 8:
            raise ValueError("--hours должен быть больше нуля и не больше 8")
        if args.steps is not None and args.steps < 1:
            raise ValueError("--steps должен быть положительным")
        if args.layers is not None and args.layers < 1:
            raise ValueError("--layers должен быть положительным")
        if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
            raise ValueError("--lr должен быть конечным положительным числом")
        if args.progress_every < 0:
            raise ValueError("--progress-every должен быть неотрицательным")
        if args.validate_every < 0:
            raise ValueError("--validate-every должен быть неотрицательным")
        if args.paired_validation and not args.functional_validation:
            raise ValueError("--paired-validation требует --functional-validation")
        tokenizer, train, valid, manifest = load_prepared(args.prepared)
        if not manifest["ready_for_training"]:
            raise ValueError("Подготовленная выборка не прошла проверку объёма")
        from filelock import FileLock, Timeout
        from model import Config, MODEL_SIZES
        from trainer import run_training
        config = None
        if args.model_size or args.layers is not None:
            from dataclasses import replace
            from trainer import read_state

            source = args.run / "latest.pt" if args.resume else args.warm_start
            base = Config(**read_state(source)["config"]) if source else Config(vocab=tokenizer.vocab)
            width, heads = MODEL_SIZES[args.model_size] if args.model_size else (base.width, base.heads)
            config = replace(base, width=width, heads=heads, layers=args.layers or base.layers)
        args.run.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(args.run / ".train.lock"), timeout=0):
                return run_training(args.run, args.prepared, tokenizer, train, valid,
                                    hours=args.hours, seed=args.seed, resume=args.resume,
                                    warm_start=args.warm_start,
                                    functional_validation=args.functional_validation,
                                    config=config, fixed_steps=args.steps, learning_rate=args.lr,
                                    progress_every=args.progress_every,
                                    validate_every=args.validate_every,
                                    paired_validation=args.paired_validation,
                                    paired_batches=args.paired_batches)
        except Timeout as exc:
            raise RuntimeError("В этом каталоге уже идёт обучение") from exc
    if args.command == "grow-depth":
        from grow_depth import grow_depth

        print(json.dumps(grow_depth(args.checkpoint, args.out, args.layers, args.seed)))
        return 0
    if args.command == "generate":
        from trainer import cuda_device, generate, restore
        if args.max_new_tokens <= 0:
            raise ValueError("--max-new-tokens должен быть положительным")
        model, tokenizer, _ = restore(args.checkpoint, cuda_device())
        code, terminated = generate(model, tokenizer, args.prompt, args.signature, args.max_new_tokens)
        sys.stdout.write(code)
        if not terminated:
            print("\nДостигнут предел длины генерации.", file=sys.stderr)
        return 0
    if args.command == "export":
        from trainer import read_state, save

        if args.out.exists() or args.out.resolve() == args.checkpoint.resolve():
            raise ValueError("Укажите новый путь для файла весов")
        state = read_state(args.checkpoint)
        step = state["optimizer"]["step"]
        state["optimizer"] = {"step": step}
        state["run"]["purpose"] = "inference"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as staging:
            temporary = Path(staging) / "inference.pt"
            save(temporary, state)
            temporary.replace(args.out)
        parameters = sum(value.numel() for value in state["weights"].values())
        print(json.dumps({"step": step, "parameters": parameters}), flush=True)
        return 0
    from evaluation import evaluate
    if args.docker_image and not args.benchmark:
        raise ValueError("Для HumanEval-ru укажите --benchmark вместе с --docker-image")
    _, _, valid, manifest = load_prepared(args.prepared)
    result = evaluate(args.run, valid, args.benchmark, manifest, args.report, args.docker_image)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(parser().parse_args()))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        sys.exit(1)
