"""Select 100 English-Turkish test pairs from WMT17 and 20 development pairs from WMT16."""
import json
import random
from pathlib import Path

from sacrebleu.dataset import DATASETS

DATA = Path("data")
SEED = 42
N_TEST = 100
N_DEV = 20
MIN_WORDS, MAX_WORDS = 8, 40  # Skip headlines and very long sentences.


def read_pairs(name):
    """Download one WMT test set and return its (source, reference) pairs for en-tr."""
    dataset = DATASETS[name]
    dataset.process_to_text("en-tr")
    src = Path(dataset.get_source_file("en-tr")).read_text(encoding="utf-8").splitlines()
    ref = Path(dataset.get_reference_files("en-tr")[0]).read_text(encoding="utf-8").splitlines()
    assert len(src) == len(ref), "source and reference files must have the same number of lines"
    return list(zip(src, ref))


def sample(pairs, n):
    """Select n pairs at random (fixed seed) from the pairs with a normal length."""
    ok = [i for i, (src, _) in enumerate(pairs) if MIN_WORDS <= len(src.split()) <= MAX_WORDS]
    return sorted(random.Random(SEED).sample(ok, n))


def write(path, pairs, ids):
    with path.open("w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "src": pairs[i][0], "ref": pairs[i][1]}, ensure_ascii=False) + "\n")
    print(f"{path}: {len(ids)} pairs")


def main():
    DATA.mkdir(exist_ok=True)
    test = read_pairs("wmt17")  # newstest2017: only for the final scores
    write(DATA / "test.jsonl", test, sample(test, N_TEST))
    dev = read_pairs("wmt16")  # newstest2016: only for few-shot examples and prompt trials
    write(DATA / "dev.jsonl", dev, sample(dev, N_DEV))


if __name__ == "__main__":
    main()