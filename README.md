# Мини-трансформер для Python

Учебный decoder-only трансформер. По описанию на русском и необязательной сигнатуре генерирует короткую функцию на Python.

Байтовый BPE, причинное внимание, обратный проход и AdamW реализованы вручную. PyTorch выполняет вычисления на CUDA, autograd используется для проверки градиентов. Выбранная модель — **21,3 млн параметров, 6 слоёв, контекст 512 токенов**. Обучалась на RTX 4060 с 8 ГБ.

## Быстрый запуск

Нужны Python 3.11 и [PyTorch с поддержкой CUDA](https://pytorch.org/get-started/locally/). Команды выполняются из корня репозитория.

```text
python -m pip install -r requirements.txt
python -X utf8 mini_transformer/cli.py generate --checkpoint examples/demo.pt --prompt "Удвой число."
```

Демо возвращает функцию с `return x * 2`. Для запуска обученной модели скачайте `final-python-ru.pt` из [релиза v0.1.0](https://github.com/gvbelavin/mini-transformer/releases/tag/v0.1.0) и укажите его в `--checkpoint`. Проверки на CPU запускаются командой `python -X utf8 mini_transformer/checks.py --cpu`.

## Результаты

На [локальном бенчмарке](benchmarks/python-ru-v1.json) модель решила **68 из 112 задач с первой попытки (60,7%)**. На незнакомых семействах результат составил **0 из 24**. Дополнительные 600 шагов снизили результат до 65 из 112. Замер HumanEval-ru отложен до запуска изолированного Docker.

[Как воспроизвести обучение и замеры](docs/experiments.ru.md) · [Отчёт с примерами](results/final-transfer-report.json) · [Сравнение глубины 6 и 12 слоёв](results/depth-scaling-report.json)
