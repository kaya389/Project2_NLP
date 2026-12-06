"""Live test: translate some sentences at the given temperatures and show the metrics at once."""
import argparse
from pathlib import Path

from score import METRICS, clean, corpus_scores, sentence_scores
from translate import DATA, MODELS, ask, build_messages, load_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", type=int, default=[], help="ids from data/test.jsonl")
    parser.add_argument("--new", help="text file: one sentence on each line as English | your Turkish reference")
    parser.add_argument("--temps", nargs="+", type=float, default=[0.1, 1.2])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", choices=MODELS, default="base")
    args = parser.parse_args()

    test = {pair["id"]: pair for pair in load_jsonl(DATA / "test.jsonl")}
    pairs = [test[i] for i in args.ids]
    if args.new:
        for n, line in enumerate(Path(args.new).read_text(encoding="utf-8-sig").splitlines(), 1):
            if line.strip():
                src, _, ref = line.partition("|")
                pairs.append({"id": f"new{n}", "src": src.strip(), "ref": ref.strip()})

    hyps = {t: [] for t in args.temps}
    for pair in pairs:
        print(f"\n=== {pair['id']}\nSRC : {pair['src']}\nREF : {pair['ref'] or '(no reference)'}")
        for t in args.temps:
            raw = ask(build_messages(pair["src"]), t, args.seed, MODELS[args.model])["message"]["content"]
            hyp = clean(raw, pair["src"])
            hyps[t].append(hyp)
            scores = "  ".join(f"{m} {v:5.1f}" for m, v in sentence_scores(hyp, pair["ref"]).items()) if pair["ref"] else ""
            print(f"T={t:<4}: {hyp}\n        {scores}")

    with_ref = [i for i, p in enumerate(pairs) if p["ref"]]
    if with_ref:
        print(f"\ncorpus scores of these {len(with_ref)} sentences")
        for t in args.temps:
            scores = corpus_scores([hyps[t][i] for i in with_ref], [pairs[i]["ref"] for i in with_ref])
            print(f"T={t:<4}: " + "  ".join(f"{m} {scores[m]:5.1f}" for m in METRICS))


if __name__ == "__main__":
    main()