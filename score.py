"""Clean the outputs, compute corpus-level BLEU, chrF and METEOR, and draw the temperature graph."""
import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Write the graph to a file. Do not open a window.
import matplotlib.pyplot as plt
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

from translate import DATA, RESULTS, load_jsonl

BLEU_CORPUS = BLEU()  # sacrebleu defaults: tokenizer 13a, mixed case, exp smoothing
BLEU_SENTENCE = BLEU(effective_order=True)  # one sentence: use only the n-gram orders that exist
CHRF_METRIC = CHRF()  # sacrebleu defaults: character 6-grams, beta 2
TOKENIZE = Tokenizer13a()  # the same tokenizer as BLEU, also used for METEOR
PREFIX = re.compile(r"^\s*(turkish|türkçe|translation|çeviri)\s*:\s*", re.IGNORECASE)
METRICS = ["BLEU", "chrF", "METEOR"]


def tr_lower(text):
    """Make Turkish text lower case (İ -> i, I -> ı)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def clean(raw, src):
    """Remove the extra parts that the model sometimes adds around the translation."""
    text = " ".join(raw.split())  # join the lines and remove extra spaces
    text = PREFIX.sub("", text)  # remove a label such as "Turkish:"
    if len(text) > 1 and text[0] == text[-1] == '"' and not src.startswith('"'):
        text = text[1:-1].strip()  # remove quotes that are not in the source
    return text


def meteor(hyp, ref):
    """METEOR for one sentence. NLTK uses English stems and synonyms, so for Turkish it is mostly exact match."""
    return meteor_score([TOKENIZE(ref).split()], TOKENIZE(hyp).split(), preprocess=tr_lower)


def corpus_scores(hyps, refs):
    """Corpus-level scores. METEOR has no corpus form in NLTK, so we use the mean of the sentence scores."""
    return {
        "BLEU": BLEU_CORPUS.corpus_score(hyps, [refs]).score,
        "chrF": CHRF_METRIC.corpus_score(hyps, [refs]).score,
        "METEOR": 100 * statistics.mean(meteor(h, r) for h, r in zip(hyps, refs)),
    }


def sentence_scores(hyp, ref):
    """Scores for one sentence."""
    return {
        "BLEU": BLEU_SENTENCE.sentence_score(hyp, [ref]).score,
        "chrF": CHRF_METRIC.sentence_score(hyp, [ref]).score,
        "METEOR": 100 * meteor(hyp, ref),
    }


def load_run(path, test):
    """Return the cleaned outputs of one run in the order of the test set, or None if the run is not complete."""
    outputs = {row["id"]: row for row in load_jsonl(path)}
    if any(pair["id"] not in outputs for pair in test):
        return None
    return [clean(outputs[pair["id"]]["raw"], pair["src"]) for pair in test], list(outputs.values())


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def draw_graph(table, path, n_sentences):
    """Draw one line for each metric: mean over the seeds, with the standard deviation as error bars."""
    temps = sorted(table)
    plt.figure(figsize=(6, 4))
    for metric in METRICS:
        means = [mean_std(table[t][metric])[0] for t in temps]
        stds = [mean_std(table[t][metric])[1] for t in temps]
        plt.errorbar(temps, means, yerr=stds, marker="o", capsize=4, label=metric)
    plt.xticks(temps)
    plt.xlabel("temperature")
    plt.ylabel("score (0-100)")
    plt.title(f"Effect of temperature on the metrics (EN→TR, {n_sentences} sentences)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    print(f"\ngraph: {path}")


def write_sentences(path, test, hyps):
    """Write sentence-level scores to a CSV file (Excel can open it) to look for disagreements."""
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "BLEU", "chrF", "METEOR", "length_ratio", "src", "ref", "hyp"])
        for pair, hyp in zip(test, hyps):
            s = sentence_scores(hyp, pair["ref"])
            ratio = len(hyp) / max(len(pair["ref"]), 1)
            writer.writerow([pair["id"], f"{s['BLEU']:.1f}", f"{s['chrF']:.1f}", f"{s['METEOR']:.1f}",
                             f"{ratio:.2f}", pair["src"], pair["ref"], hyp])
    print(f"sentence scores: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="base")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--detail", default="0.1_s1", help="temperature_seed of the run for the sentence file")
    args = parser.parse_args()

    test = load_jsonl(DATA / "test.jsonl")
    extra = f"_{args.shots}shot" if args.shots else ""
    table = defaultdict(lambda: defaultdict(list))  # temperature -> metric -> one value for each seed
    outputs = defaultdict(dict)  # temperature -> seed -> cleaned outputs
    print(f"{'run':28}{'BLEU':>8}{'chrF':>8}{'METEOR':>8}{'tok/word':>10}{'sec':>7}{'exact':>7}")
    for path in sorted(RESULTS.glob(f"{args.model}_t*_s*{extra}.jsonl")):
        if not extra and "shot" in path.name:
            continue
        loaded = load_run(path, test)
        if loaded is None:
            print(f"{path.name:28} not complete, skipped")
            continue
        hyps, rows = loaded
        temperature, seed = rows[0]["temperature"], rows[0]["seed"]
        scores = corpus_scores(hyps, [p["ref"] for p in test])
        for metric in METRICS:
            table[temperature][metric].append(scores[metric])
        outputs[temperature][seed] = hyps
        words = sum(len(h.split()) for h in hyps)
        tokens = sum(r["output_tokens"] or 0 for r in rows)
        seconds = statistics.mean(r["seconds"] for r in rows)
        # Same text as the reference: rare without memorization, so a high count suggests contamination.
        exact = sum(h == p["ref"].strip() for h, p in zip(hyps, test))
        print(f"{path.name:28}" + "".join(f"{scores[m]:>8.2f}" for m in METRICS)
              + f"{tokens / max(words, 1):>10.2f}{seconds:>7.1f}{exact:>7}")
    if not table:
        print("no complete run")
        return

    print(f"\n{'temperature':12}" + "".join(f"{m + ' mean±std':>18}" for m in METRICS) + "   seeds   same output in all seeds")
    for t in sorted(table):
        cells = "".join(f"{mean_std(table[t][m])[0]:>11.2f} ±{mean_std(table[t][m])[1]:>5.2f}" for m in METRICS)
        runs = list(outputs[t].values())
        same = sum(len({run[i] for run in runs}) == 1 for i in range(len(test))) if len(runs) > 1 else "-"
        print(f"{t:<12}{cells}   {len(runs):>5}   {same}")

    print("\nsignatures")
    print("  BLEU:", BLEU_CORPUS.get_signature())
    print("  chrF:", CHRF_METRIC.get_signature())
    print("  METEOR: nltk meteor_score, 13a tokens, tr_lower, mean of sentence scores")

    temp, seed = args.detail.split("_s")
    hyps = outputs.get(float(temp), {}).get(int(seed))
    if hyps:
        refs = [p["ref"] for p in test]
        sentence_bleu = statistics.mean(BLEU_SENTENCE.sentence_score(h, [r]).score for h, r in zip(hyps, refs))
        print(f"\nrun t{temp} s{seed}: corpus BLEU = {BLEU_CORPUS.corpus_score(hyps, [refs]).score:.2f}, "
              f"mean of sentence BLEU = {sentence_bleu:.2f}")
        write_sentences(RESULTS / f"sentences_{args.model}_t{temp}_s{seed}{extra}.csv", test, hyps)
    draw_graph(table, RESULTS / f"temperature_graph_{args.model}{extra}.png", len(test))


if __name__ == "__main__":
    main()


"""
run                             BLEU    chrF  METEOR  tok/word    sec  exact
base_t0.1_s1.jsonl             13.70   49.81   39.22      2.32    7.9      0
base_t0.1_s2.jsonl             14.15   49.99   40.32      2.34    8.4      0
base_t0.1_s3.jsonl             13.79   49.94   40.64      2.34    7.5      0
base_t0.7_s1.jsonl             11.45   46.06   33.90      2.36    8.1      0
base_t0.7_s2.jsonl             12.87   49.26   39.50      2.32    7.3      0
base_t0.7_s3.jsonl             12.63   49.05   39.27      2.33    7.6      0
base_t1.2_s1.jsonl              9.47   42.72   31.08      2.43   33.2      0
base_t1.2_s2.jsonl             12.96   47.08   36.95      2.35    7.3      0
base_t1.2_s3.jsonl             11.32   47.06   36.43      2.34    7.6      0

temperature      BLEU mean±std     chrF mean±std   METEOR mean±std   seeds   same output in all seeds
0.1               13.88 ± 0.24      49.91 ± 0.09      40.06 ± 0.75       3   23
0.7               12.32 ± 0.76      48.12 ± 1.79      37.56 ± 3.17       3   1
1.2               11.25 ± 1.75      45.62 ± 2.51      34.82 ± 3.25       3   0

signatures
  BLEU: nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
  chrF: nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
  METEOR: nltk meteor_score, 13a tokens, tr_lower, mean of sentence scores

run t0.1 s1: corpus BLEU = 13.70, mean of sentence BLEU = 14.07
sentence scores: results\sentences_base_t0.1_s1.csv

graph: results\temperature_graph_base.png
"""