"""Reversible UTF-8 byte BPE with deterministic training."""

from collections import Counter, defaultdict
from functools import lru_cache
import heapq
import re


PAD, CODE, EOS = range(256, 259)
FIRST_MERGE = 259
PIECES = re.compile(r"\r\n|\n|\r|[^\S\r\n]+|[\w]+|[^\w\s]+", re.UNICODE)


def merge_pair(word, pair, token):
    result = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            result.append(token)
            i += 2
        else:
            result.append(word[i])
            i += 1
    return tuple(result)


class ByteBPE:
    def __init__(self, merges):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {pair: FIRST_MERGE + i for i, pair in enumerate(self.merges)}
        self.bytes = {byte: bytes([byte]) for byte in range(256)}
        for pair, token in self.ranks.items():
            self.bytes[token] = self.bytes[pair[0]] + self.bytes[pair[1]]

    @property
    def vocab(self):
        return FIRST_MERGE + len(self.merges)

    @classmethod
    def fit(cls, texts, vocab=2048):
        frequencies = Counter(piece for text in texts for piece in PIECES.findall(text))
        words = [tuple(piece.encode("utf-8")) for piece in frequencies]
        weights = list(frequencies.values())
        members = defaultdict(set)
        counts = Counter()
        for i, word in enumerate(words):
            for pair, n in Counter(zip(word, word[1:])).items():
                counts[pair] += n * weights[i]
                members[pair].add(i)
        heap = [(-count, pair) for pair, count in counts.items()]
        heapq.heapify(heap)
        merges = []
        while heap and FIRST_MERGE + len(merges) < vocab:
            negative, pair = heapq.heappop(heap)
            if -negative != counts[pair]:
                continue
            if -negative < 2:
                break
            token = FIRST_MERGE + len(merges)
            merges.append(pair)
            changed = set()
            for i in tuple(members[pair]):
                old = Counter(zip(words[i], words[i][1:]))
                words[i] = merge_pair(words[i], pair, token)
                new = Counter(zip(words[i], words[i][1:]))
                for key in old.keys() | new.keys():
                    counts[key] += (new[key] - old[key]) * weights[i]
                    if new[key]:
                        members[key].add(i)
                    else:
                        members[key].discard(i)
                    changed.add(key)
            for key in changed:
                if counts[key] >= 2:
                    heapq.heappush(heap, (-counts[key], key))
        return cls(merges)

    @lru_cache(maxsize=16384)
    def encode_piece(self, piece):
        word = tuple(piece.encode("utf-8"))
        while len(word) > 1:
            candidates = [(self.ranks[pair], pair) for pair in zip(word, word[1:])
                          if pair in self.ranks]
            if not candidates:
                break
            token, pair = min(candidates)
            word = merge_pair(word, pair, token)
        return word

    def encode(self, text):
        return [token for piece in PIECES.findall(text) for token in self.encode_piece(piece)]

    def decode(self, ids):
        return b"".join(self.bytes[token] for token in ids).decode("utf-8")

    def prompt(self, description, signature=None):
        text = description.strip()
        if not text:
            raise ValueError("Введите описание задачи")
        if signature:
            text += "\nСигнатура: " + signature.strip()
        return self.encode(text) + [CODE]

    def example(self, description, solution, signature=None):
        prompt = self.prompt(description, signature)
        return {"tokens": prompt + self.encode(solution) + [EOS], "answer": len(prompt)}
