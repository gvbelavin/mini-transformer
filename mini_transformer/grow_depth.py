"""Expand a pretrained Transformer by inserting identity residual blocks."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from model import Config, Transformer
from trainer import file_hash, read_state, save


def grow_depth(checkpoint, out, layers, seed):
    if out.exists() or out.resolve() == checkpoint.resolve():
        raise ValueError("Укажите новый путь для файла весов")
    state = read_state(checkpoint)
    config = Config(**state["config"])
    if layers <= config.layers:
        raise ValueError("--layers должен превышать глубину исходной модели")

    expanded_config = replace(config, layers=layers)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Transformer(expanded_config, "cpu")
    weights = model.params.values
    inherited = [index * layers // config.layers for index in range(config.layers)]
    for name, value in state["weights"].items():
        if name.startswith("blocks."):
            _, index, suffix = name.split(".", 2)
            name = f"blocks.{inherited[int(index)]}.{suffix}"
        weights[name].copy_(value)

    for index in sorted(set(range(layers)) - set(inherited)):
        block = model.blocks[index]
        for projection in (block.attention.proj, block.contract):
            weights[projection.weight].zero_()
            weights[projection.bias].zero_()

    before = sum(value.numel() for value in state["weights"].values())
    after = sum(value.numel() for value in weights.values())
    source = {"sha256": file_hash(checkpoint), "layers": config.layers, "seed": seed}
    out.parent.mkdir(parents=True, exist_ok=True)
    expanded = {
        "version": state["version"],
        "config": asdict(expanded_config),
        "merges": state["merges"],
        "weights": weights,
        "optimizer": {"step": state["optimizer"]["step"]},
        "run": {"expanded_from": source},
    }
    with TemporaryDirectory(dir=out.parent) as staging:
        temporary = Path(staging) / "expanded.pt"
        save(temporary, expanded)
        temporary.rename(out)
    return {"original_parameters": before, "expanded_parameters": after, **source}
