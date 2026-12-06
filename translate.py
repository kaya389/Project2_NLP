"""Translate the test sentences with an Ollama model and save the raw outputs."""
import argparse
import json
import time
import urllib.request
from pathlib import Path

DATA = Path("data")
RESULTS = Path("results")
OLLAMA_URL = "http://localhost:11434/api/chat"
MODELS = {
    "base": "hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M",
    "tr": "hf.co/yusufbaykaloglu/qwen3.5-4b-turkish-sft-gguf:Q4_K_M",
}
# These options are the same in all runs. Only temperature and seed change.
OPTIONS = {"top_k": 40, "top_p": 0.9, "num_ctx": 2048, "num_predict": 256}
    #how model will choose next token: top_k, top_p
        #top_k: keep the heighest possible 40 tokens, make others 0
        #top_p: sort tokens and keep them until their sum of probability becomes 0.9
        #keep reasonable candidates even temperature is high
    #limit of token #: num_ctx, num_predict
    #other options are ollama's default
        #repeat_penalty = 1.0 , repeat_last_n = 64, min_p = 0.0, presence_penalty = 0, frequency_penalty = 0
    
SYSTEM_PROMPT = "You are a professional translator from English to Turkish. Your job is to transtale the given sentence(s) to Turkish version with the exact same number of sentence(s)"
USER_TEMPLATE = (
    "Translate the English sentence into Turkish.\n"
    "Write only the Turkish translation. Do not add notes or explanations.\n\n"
    "English: {src}\n"
    "Turkish:"
)


def load_jsonl(path):
    """Read a .jsonl file and return a list of dicts. utf-8-sig also reads files with a BOM."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def build_messages(src, examples=()):
    """Make the chat messages. Each example becomes one user turn and one assistant turn."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in examples:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(src=ex["src"])})
        messages.append({"role": "assistant", "content": ex["ref"]})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(src=src)})
    return messages


def ask(messages, temperature, seed, model=MODELS["base"]):
    """Send one chat request to Ollama and return the full response."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {**OPTIONS, "temperature": temperature, "seed": seed},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))


def run_name(model, temperature, seed, shots):
    """Return the file name of one run, e.g. base_t0.7_s1.jsonl."""
    extra = f"_{shots}shot" if shots else ""
    return f"{model}_t{temperature}_s{seed}{extra}.jsonl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="base")
    parser.add_argument("--temps", nargs="+", type=float, default=[0.1, 0.7, 1.2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--shots", type=int, choices=[0, 3], default=0)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N sentences (for a quick test)")
    args = parser.parse_args()

    test = load_jsonl(DATA / "test.jsonl")[: args.limit]
    examples = load_jsonl(DATA / "dev.jsonl")[: args.shots]  # never from the test set
    RESULTS.mkdir(exist_ok=True)

    # All temperatures for seed 1 first: if time is short, you have one full seed.
    for seed in args.seeds:
        for temperature in args.temps:
            path = RESULTS / run_name(args.model, temperature, seed, args.shots)
            done = {row["id"] for row in load_jsonl(path)} if path.exists() else set()
            with path.open("a", encoding="utf-8") as out:
                for n, pair in enumerate(test, 1):
                    if pair["id"] in done:
                        continue
                    start = time.time()
                    answer = ask(build_messages(pair["src"], examples), temperature, seed, MODELS[args.model])
                    row = {
                        "id": pair["id"],
                        "raw": answer["message"]["content"],
                        "temperature": temperature,
                        "seed": seed,
                        "seconds": round(time.time() - start, 2),
                        "prompt_tokens": answer.get("prompt_eval_count"),
                        "output_tokens": answer.get("eval_count"),
                        "done_reason": answer.get("done_reason"),
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(f"{path.name} [{n}/{len(test)}] {row['seconds']} s")


if __name__ == "__main__":
    main()