#German to English, Multi30k.

from collections import Counter
import gzip
from pathlib import Path
import random
from urllib.request import urlopen

import torch
from torch.nn.utils.rnn import pad_sequence

UNK, PAD, BOS, EOS = range(4)
SPECIAL = ["<unk>", "<blank>", "<s>", "</s>"]
DATA_URL = "https://raw.githubusercontent.com/multi30k/dataset/master/data/task1/raw/"


def lines(folder, split, language):
    path = Path(folder) / f"{split}.{language}.gz"
    if not path.exists():
        try:
            with urlopen(DATA_URL + path.name, timeout=60) as response:
                raw = response.read()
            text = gzip.decompress(raw).decode("utf8")
        except (OSError, EOFError, UnicodeError) as error:
            raise RuntimeError(f"Enable Internet or place {path.name} in {folder}") from error
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    else:
        text = gzip.decompress(path.read_bytes()).decode("utf8")
    return text.splitlines()


def tokenize(tokenizer, texts):
    for doc in tokenizer.pipe(texts):
        yield [token.text.lower() for token in doc]


def read_split(folder, name, tokenizers, max_len=100):
    de, en = [lines(folder, name, lang) for lang in ("de", "en")]
    if len(de) != len(en):
        raise ValueError(f"{name} has unaligned source and reference files")
    pairs = zip(tokenize(tokenizers[0], de), tokenize(tokenizers[1], en))
    return [(s, t) for s, t in pairs if max(len(s), len(t)) <= max_len]


def vocabulary(train, min_count=3):
    words = dict.fromkeys(SPECIAL)
    for side in (1, 0):
        counts = Counter(word for pair in train for word in pair[side])
        for word in sorted(counts, key=lambda w: (-counts[w], w)):
            if counts[word] >= min_count:
                words[word] = None
    return list(words)


def encode(tokens, index):
    return torch.tensor([BOS, *(index.get(w, UNK) for w in tokens), EOS], dtype=torch.long)


def numericalize(pairs, index):
    return [(encode(s, index), encode(t, index)) for s, t in pairs]


def batches(data, batch_size, shuffle=False):
    ids = list(range(len(data)))
    if shuffle:
        random.shuffle(ids)
    groups = []
    pool = 100 * batch_size
    for start in range(0, len(ids), pool):
        chunk = sorted(ids[start : start + pool], key=lambda i: (len(data[i][0]), len(data[i][1])))
        groups.extend(chunk[j : j + batch_size] for j in range(0, len(chunk), batch_size))
    if shuffle:
        random.shuffle(groups)
    for group in groups:
        source, target = zip(*(data[j] for j in group))
        yield (
            pad_sequence(source, batch_first=True, padding_value=PAD),
            pad_sequence(target, batch_first=True, padding_value=PAD),
        )
