"""
wmt17
    what if our model seen it before
        bleu will be the most successfull
hypothesis: llm's outputs
reference: true translations on dataset
metric: formula that compares these 2 list and gives a score
türkçe->english
BERTScore may value different worded but same meaning translations
word n grams: "the cat"
char n grams: "ca", "at"
precision: true positive preds / all positive preds made
    pozitif dediklerimin kaçı gerçekten doğru?
recall: true positive / all actual positives
    gerçek pozitiflerin kaçını bulabildim
F1 = 2 * P * R / (P + R)
BLEU = BP * pi(n=1 < N)precision^w
    BP = 1 if candidate length > ref length else e^(1 - r/c)
    precision: n-gram precisions, w = 1/N (N = 4)
METEOR
    cat ~= cats
    1.
        1. same words
        2. words with same roots
        3. synonyms (WordNet)
            WordNet works only at english
            is there turkish wordnet?
                kenet and balkanet, balkanet is older and don't have ready package
                for meteor, there is no turkish wordnet module so you can't plug it in and try to evaluate.
                for nltk's meteor_score, if you use PorterStemmer, model will apply english rules to turkish word and there will be irrelevant word root.
    2.
        P = m / h
        R = m / r
    3. 
        fmean = 10 * P * R / (R + 9 * P)
    ex.
        ref: the cat sat on a mat
        hyp: the cat
            P = 2 / 2
            R = 2 / 6
        f1 = 2 * 1/3 / (4/3) = 1 / 2
        fmean = 10 * 1 / 3 / (1/3 + 9)
            10/3 / 28/3 = 10 / 28
    4.
        ref: the cat sat on a mat
        hyp: on a mat sat the cat
        these sentences, how many chunksly same at the same row?
            [on a mat] [sat] [the cat] -> 3 chunks
        words used at both are same m = 6
        Penalty = 0.5 (chunks / m)^3 = 1 / 16

    5.
        METEOR = fmean * (1 - Penalty)
chrF
    BLEU says cats != cat.
    chrF => ca, at, cat; only one s is missing
    0.
        "the cat"  →  "thecat"
        th, he, ec, ca, at
    1.  (P: how many is true you written) (R: how many you find from ref)
        n   hyp             ref         matching        P       R
        1   c,a,t,s         c,a,t       3               3/4     3/3
        2   ca, at, ts      ca, at      2               2/3     2/2
        3   cat, ats        cat         1               1/2     1/1
        normally chrF goes until 6
    2.
        P = 3/4 + 2/3 + 1/2 = 0.64
        R = 1
    3.
        chrF = (1 + B^2) * P * R / (B^2*P + R)
        B ~ value amount you will give to recall
    4.
        ref cat, hyp cats P:0.64, R:1, F1: 0.78, chrF:0.90
        ref cats, hyp cat: 1.00, 0.64, 0.78, 0.69
        (chrF penalties forgetting s more)
        chrF++, adds word n-grams too, sacrebleu - word_order = 2
BERTScore
    0.
        embedding, synonyms place near
        BERT reads the word with the whole sentence, river bank - bank account
            banks get different vectors
    1.
        ref: the cat is big
        hyp: cat is large
    2.
        hyp ↓ / ref →	the	    cat	    is	    big	    biggest of row
        cat	            0.30	0.95	0.20	0.30	0.95
        is	            0.40	0.20	0.98	0.30	0.98
        large	        0.20	0.30	0.30	0.90	0.90
        biggest of col	0.40	0.95	0.98	0.90	
        cos(x, y) = (x · y) / (‖x‖ · ‖y‖) (how much 2 vectors look to same direction)
    3.
        Precision = P = (0.95 + 0.98 + 0.90) / 3 = 0.94 (choose best match for each word)
        Recall = R = (0.40 + 0.95 + 0.98 + 0.90) / 4 = 0.81 (is there a good match for each word at reference)
    4.
        F = 2 * P * R / (P + R) = 0.87
    4.1
        idf, R = totals(idf(word)) * best_match(word) / totals(idf(word))
            words like "the" are widespread, so we multiply it with it's idf score which low because of it's widespreadness
    4.2
        baseline rescaling (rescale_with_baseline = True)
        BERT vectors generally looks similar so sentences get squezed between some values
        F' = (F − b) / (1 − b)
        ex: (b = 0.83):  (0.87 − 0.83) / (1 − 0.83)  ≈  0.24
        BLEU, chrF looks only words and their rows, but BERTScore evaluates sentences and give point to their avg.

"""