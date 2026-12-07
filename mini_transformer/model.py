"""Decoder-only Transformer with explicit tensor gradients."""

from dataclasses import dataclass
import math

import torch


MODEL_SIZES = {"small": (256, 4), "wide": (384, 6), "large": (512, 8)}


@dataclass(frozen=True)
class Config:
    vocab: int = 2048
    context: int = 512
    width: int = 256
    layers: int = 6
    heads: int = 4


class Parameters:
    def __init__(self, device, dtype):
        self.device = torch.device(device)
        self.dtype = dtype
        self.values = {}
        self.grads = {}

    def add(self, name, shape, constant=None, std=0.02):
        value = torch.empty(shape, device=self.device, dtype=self.dtype)
        value.fill_(constant) if constant is not None else value.normal_(std=std)
        self.values[name] = value
        self.grads[name] = torch.zeros_like(value)

    def zero(self):
        for grad in self.grads.values():
            grad.zero_()


class Linear:
    def __init__(self, params, name, inputs, outputs, *, bias=True, std=0.02):
        self.params = params
        self.weight = name + ".weight"
        self.bias = name + ".bias" if bias else None
        params.add(self.weight, (inputs, outputs), std=std)
        if self.bias:
            params.add(self.bias, (outputs,), 0)

    def forward(self, x, cache):
        if cache:
            self.input = x
        result = x @ self.params.values[self.weight]
        if self.bias:
            result = result + self.params.values[self.bias]
        return result

    def backward(self, grad):
        x = self.input.flatten(end_dim=-2)
        flat = grad.flatten(end_dim=-2)
        self.params.grads[self.weight].addmm_(x.T, flat)
        if self.bias:
            self.params.grads[self.bias].add_(flat.sum(0))
        return grad @ self.params.values[self.weight].T


class LayerNorm:
    def __init__(self, params, name, width):
        self.params = params
        self.scale = name + ".scale"
        self.bias = name + ".bias"
        params.add(self.scale, (width,), 1)
        params.add(self.bias, (width,), 0)

    def forward(self, x, cache):
        centered = x - x.mean(dim=-1, keepdim=True)
        inverse = (centered.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
        normalized = centered * inverse
        if cache:
            self.saved = normalized, inverse
        return normalized * self.params.values[self.scale] + self.params.values[self.bias]

    def backward(self, grad):
        normalized, inverse = self.saved
        axes = tuple(range(grad.ndim - 1))
        self.params.grads[self.scale].add_((grad * normalized).sum(dim=axes))
        self.params.grads[self.bias].add_(grad.sum(dim=axes))
        scaled = grad * self.params.values[self.scale]
        return inverse * (scaled - scaled.mean(-1, keepdim=True)
                          - normalized * (scaled * normalized).mean(-1, keepdim=True))


class Attention:
    def __init__(self, params, name, config, residual_std):
        self.heads = config.heads
        self.depth = config.width // config.heads
        self.scale = 1 / math.sqrt(self.depth)
        self.qkv = Linear(params, name + ".qkv", config.width, 3 * config.width)
        self.proj = Linear(params, name + ".proj", config.width, config.width,
                           std=residual_std)

    def forward(self, x, mask, cache):
        batch, steps, width = x.shape
        combined = self.qkv.forward(x, cache).reshape(batch, steps, 3, self.heads, self.depth)
        q, k, v = combined.permute(2, 0, 3, 1, 4).unbind(0)
        logits = (q @ k.transpose(-2, -1)) * self.scale
        probabilities = logits.masked_fill(mask, -torch.inf).softmax(-1)
        if cache:
            self.saved = q, k, v, probabilities
        mix = (probabilities @ v).transpose(1, 2).reshape(batch, steps, width)
        return self.proj.forward(mix, cache)

    def backward(self, grad):
        q, k, v, probabilities = self.saved
        batch, steps, width = grad.shape
        mix_grad = self.proj.backward(grad).reshape(batch, steps, self.heads, self.depth)
        mix_grad = mix_grad.transpose(1, 2)
        dv = probabilities.transpose(-2, -1) @ mix_grad
        dp = mix_grad @ v.transpose(-2, -1)
        ds = probabilities * (dp - (dp * probabilities).sum(-1, keepdim=True))
        dq = (ds @ k) * self.scale
        dk = (ds.transpose(-2, -1) @ q) * self.scale
        combined = torch.stack((dq, dk, dv), dim=2).transpose(1, 3)
        return self.qkv.backward(combined.reshape(batch, steps, 3 * width))


class Block:
    def __init__(self, params, name, config):
        width = config.width
        residual_std = 0.02 / math.sqrt(2 * config.layers)
        self.norm1 = LayerNorm(params, name + ".norm1", width)
        self.norm2 = LayerNorm(params, name + ".norm2", width)
        self.attention = Attention(params, name + ".attention", config, residual_std)
        self.expand = Linear(params, name + ".expand", width, 4 * width)
        self.contract = Linear(params, name + ".contract", 4 * width, width,
                               std=residual_std)

    def forward(self, x, mask, cache):
        x = x + self.attention.forward(self.norm1.forward(x, cache), mask, cache)
        hidden = self.expand.forward(self.norm2.forward(x, cache), cache)
        # SiLU has a simple derivative and avoids a separate approximation.
        gate = hidden.sigmoid()
        if cache:
            self.saved = hidden, gate
        return x + self.contract.forward(hidden * gate, cache)

    def backward(self, grad):
        hidden, gate = self.saved
        feedforward = self.contract.backward(grad) * (gate * (1 + hidden * (1 - gate)))
        grad = grad + self.norm2.backward(self.expand.backward(feedforward))
        return grad + self.norm1.backward(self.attention.backward(grad))


class Transformer:
    def __init__(self, config, device, dtype=torch.float32):
        if config.width % config.heads:
            raise ValueError("Ширина модели должна делиться на число голов")
        self.config = config
        self.params = Parameters(device, dtype)
        self.params.add("tokens", (config.vocab, config.width))
        self.params.add("positions", (config.context, config.width))
        self.blocks = [Block(self.params, f"blocks.{i}", config) for i in range(config.layers)]
        self.norm = LayerNorm(self.params, "norm", config.width)
        self.output = Linear(self.params, "output", config.width, config.vocab, bias=False)
        self.mask = torch.ones(config.context, config.context, dtype=torch.bool,
                               device=device).triu(diagonal=1)

    def forward(self, ids, *, cache=False, last_only=False, output_positions=None):
        steps = ids.shape[1]
        if not 0 < steps <= self.config.context:
            raise ValueError("Длина входа выходит за пределы контекста модели")
        if cache and (last_only or output_positions is not None):
            raise ValueError("Для обучения нужны логиты всех позиций")
        if cache:
            self.ids = ids
        x = self.params.values["tokens"][ids] + self.params.values["positions"][:steps]
        for block in self.blocks:
            x = block.forward(x, self.mask[:steps, :steps], cache)
        if output_positions is not None:
            batch_indices = torch.arange(ids.shape[0], device=ids.device)
            x = x[batch_indices, output_positions].unsqueeze(1)
        elif last_only:
            x = x[:, -1:, :]
        return self.output.forward(self.norm.forward(x, cache), cache)

    @torch.no_grad()
    def backward(self, grad):
        grad = self.norm.backward(self.output.backward(grad))
        for block in reversed(self.blocks):
            grad = block.backward(grad)
        self.params.grads["positions"][:grad.shape[1]].add_(grad.sum(0))
        self.params.grads["tokens"].index_add_(0, self.ids.flatten(), grad.flatten(0, 1))


@torch.no_grad()
def cross_entropy(logits, targets, *, gradient=False, weights=None):
    """Return summed loss and an optional gradient. Targets below zero are ignored."""
    valid = targets.ge(0)
    if weights is not None:
        valid = valid * weights
    safe = targets.clamp_min(0).unsqueeze(-1)
    selected = logits.gather(-1, safe).squeeze(-1)
    loss = ((logits.logsumexp(-1) - selected) * valid).sum()
    if not gradient:
        return loss
    grad = logits.softmax(-1)
    grad.scatter_add_(-1, safe, -torch.ones_like(safe, dtype=grad.dtype))
    grad.mul_(valid.unsqueeze(-1))
    return loss, grad


class AdamW:
    def __init__(self, params, lr=3e-4):
        self.params = params
        self.lr = lr
        self.step_number = 0
        self.first = {key: torch.zeros_like(value) for key, value in params.values.items()}
        self.second = {key: torch.zeros_like(value) for key, value in params.values.items()}

    @torch.no_grad()
    def step(self, token_count):
        for grad in self.params.grads.values():
            grad.div_(token_count)
        norm = torch.linalg.vector_norm(torch.stack(
            [torch.linalg.vector_norm(grad) for grad in self.params.grads.values()]))
        if not torch.isfinite(norm).item():
            raise RuntimeError("Обнаружены нечисловые градиенты. Сохранённая точка пригодна для возобновления.")
        clip = (1 / (norm + 1e-6)).clamp(max=1.)
        self.step_number += 1
        correction1 = 1 - 0.9 ** self.step_number
        correction2 = 1 - 0.999 ** self.step_number
        for name, value in self.params.values.items():
            grad = self.params.grads[name].mul_(clip)
            first, second = self.first[name], self.second[name]
            first.mul_(0.9).add_(grad, alpha=0.1)
            second.mul_(0.999).addcmul_(grad, grad, value=0.001)
            if value.ndim >= 2:
                value.mul_(1 - self.lr * 0.1)
            denominator = second.sqrt().div_(math.sqrt(correction2)).add_(1e-8)
            value.addcdiv_(first, denominator, value=-self.lr / correction1)
        self.params.zero()
