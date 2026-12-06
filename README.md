2023555461 İsmail Kaya Yerlikaya
# Project II: English-to-Turkish translation and metric evaluation

## Files
- prepare_data.py: selects 100 test pairs (WMT17) and 20 development pairs (WMT16).
- translate.py: sends each sentence to Ollama and saves the raw output in results/.
- score.py: cleans the outputs, calculates BLEU, chrF and METEOR, and writes the table, the graph and a CSV file.
- live_test.py: translates some sentences and shows the scores at once (for the video).

## Steps
1. py -m pip install sacrebleu nltk matplotlib
2. py -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
3. py prepare_data.py
4. py translate.py   (3 temperatures x 3 seeds, approx. 3 hours)
5. py score.py
6. py live_test.py --new new_sentences.txt

## Model and parameters
Model: hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M, Ollama 0.40.21.
temperature 0.1 / 0.7 / 1.2, seed 1 / 2 / 3, top_k 40, top_p 0.9, num_ctx 2048, num_predict 256, think false.