"""Prepare Financial PhraseBank v1.0 (Malo et al., 2014, CC BY-NC-SA 3.0).

Use the 50% agreement set. Remove duplicate and conflicting labels, then
split by class. Keep sentence text available for later tokenizer experiments.
"""

import hashlib
import io
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "phrasebank"
NAME = "FinancialPhraseBank-v1.0"
URL = (
    "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/"
    "8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964/data/FinancialPhraseBank-v1.0.zip"
)
SHA256 = "0e1a06c4900fdae46091d031068601e3773ba067c7cecb5b0da1dcba5ce989a6"
LABELS = {"negative": 0, "neutral": 1, "positive": 2}


def read_source():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive = OUTPUT / f"{NAME}.zip"
    if archive.exists():
        raw = archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"Unexpected archive contents. Check {archive} and the source URL.")
    if not archive.exists():
        archive.write_bytes(raw)
    with ZipFile(io.BytesIO(raw)) as source:
        for filename in ("License.txt", "README.txt"):
            (OUTPUT / filename).write_bytes(source.read(f"{NAME}/{filename}"))
        return source.read(f"{NAME}/Sentences_50Agree.txt").decode("latin-1").splitlines()


def clean_rows(lines):
    sentences = {}
    votes = defaultdict(set)
    for line in lines:
        text, label = line.rsplit("@", 1)
        text = " ".join(text.split())
        if not text:
            raise ValueError("Empty sentence")
        key = text.casefold()
        sentences.setdefault(key, text)
        votes[key].add(LABELS[label.strip()])

    by_label = defaultdict(list)
    for key, labels in votes.items():
        if len(labels) == 1:
            by_label[next(iter(labels))].append(sentences[key])
    conflicts = sum(len(labels) > 1 for labels in votes.values())
    print(f"{len(lines)} rows, {len(lines) - len(votes)} duplicates, {conflicts} conflicts")
    return by_label


def order_key(text):
    # Stable across Python versions and independent of the archive's row order.
    return hashlib.sha256(text.casefold().encode("utf-8")).digest()


def main():
    by_label = clean_rows(read_source())
    splits = {"train": [], "validation": [], "test": []}
    for label, texts in by_label.items():
        texts.sort(key=order_key)
        n = round(len(texts) / 10)
        for name, subset in (("test", texts[:n]), ("validation", texts[n:2*n]),
                             ("train", texts[2*n:])):
            splits[name].extend((label, text) for text in subset)

    for name, rows in splits.items():
        # Mix classes with a separate ordering from the one used to split them.
        rows.sort(key=lambda row: order_key("mix:" + row[1]))
        path = OUTPUT / f"{name}.tsv"
        with path.open("w", encoding="utf-8", newline="") as out:
            out.write("label\tsentence\n")
            for label, text in rows:
                out.write(f"{label}\t{text}\n")
        print(f"{path}: {len(rows)} examples")


if __name__ == "__main__":
    main()
