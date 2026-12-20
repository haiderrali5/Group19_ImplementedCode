# How Much Labelled Urdu Data Does a Specialist Need?

**CS 5316 (NLP), Fall 2026 · Group 19**
Mishal Zaidi (27100132) · Haider Ali (27100058) · Syed Furqan (26100229)

This repository holds the code for our final project. We re-implement Arif et al., *"Generalists vs. Specialists: Evaluating Large Language Models for Urdu"* (Findings of EMNLP 2024), on four tasks:

- sentiment
- topic classification
- sarcasm detection
- Urdu → Roman Urdu transliteration

We also extend the paper with **data-size curves**. These show how many labelled examples a fine-tuned specialist (XLM-R-large or mT5-base) needs before it beats a prompted generalist: GPT-4-Turbo, using the authors' released predictions, and Qwen2.5-7B-Instruct, which we ran ourselves.

## Repository structure

```
Group19_ImplementedCode/
├── sentiment/
│   ├── A1_data_splits_baselines_xlmr.ipynb   # data splits + leakage removal, majority / TF-IDF baselines,
│   │                                         # shuffled-label control, XLM-R-large full-pool replication
│   ├── A2_qwen_prompting.ipynb               # Qwen2.5-7B generalist, 0/3/6-shot, scored + sampled decoding
│   ├── B1_data_size_curve.ipynb              # TF-IDF and XLM-R-large data-size curves (n = 100 ... full pool)
│   ├── B2_roman_urdu_and_bootstrap.ipynb     # Roman Urdu script experiment, RUSAD, paired bootstrap test
│   └── results/                              # JSON results written by A1, A2, B1, B2
├── topic_classification/
│   └── topic_classification.ipynb            # full pipeline: data, paper re-scoring, baselines, XLM-R curve
│                                             # (3 seeds), Qwen generalist, full-pool replication, bootstrap
├── sarcasm_detection/
│   ├── S1_sarcasm_detection.ipynb            # full pipeline: data cleaning, re-scoring, baselines,
│   │                                         # XLM-R replication + curve, Qwen generalist, crossover
│   └── S2_sarcasm_leakage_checks.ipynb       # duplicated-test-tweet analysis + bootstrap vs GPT-4 (3-shot)
└── transliteration/
    └── transliteration.ipynb                 # clean test subset, rule-based baseline, Qwen generalist,
                                              # mT5-base data-size curve, bootstrap, error analysis
```

## Where each result in the report comes from

| Report section | Notebook |
|---|---|
| Table I: tasks and training pools | A1 (sentiment), topic_classification, S1 (sarcasm), transliteration |
| Table II: replication results | A1, A2, topic_classification, S1, transliteration |
| III-A: sarcasm does not reproduce (duplicated test tweets) | S2_sarcasm_leakage_checks |
| III-A: transliteration overlap / 731-sentence clean subset | transliteration |
| Table III / III-B: scoring artefact (re-scored Llama-3-8B) | A2 (sentiment), topic_classification, S1 |
| Fig. 1 and Table IV: data-size curves and crossover | B1, B2 (sentiment), topic_classification, S1 + S2, transliteration |
| Limitations: Roman Urdu result (< 0.6 points) | B2 |

## How to run

All notebooks were run on **Kaggle** with **GPU T4 x2** (B2 and S2 run on CPU) and **Internet ON**. Each notebook clones the authors' repository (`sameearif/Generalists-vs-Specialists`) to get their released 1,000-example test sets, few-shot examples and predictions.

**Sentiment** (run in order):
1. `A1`: builds `train_pool.csv`, `val.csv`, `test.csv` and `kshot_examples.csv` from the Hugging Face Urdu IMDB dataset (`mirfan899/imdb_urdu_reviews`), then trains the baselines and XLM-R-large.
2. `A2`, `B1`, `B2`: attach A1's output as a Kaggle input (Add Input → Notebooks).

**Topic classification:** self-contained. It downloads the Urdu News Headline dataset from GitHub. Run with *Save & Run All*; it stops itself before Kaggle's 12-hour limit.

**Sarcasm:**
1. `S1`: attach the Kaggle dataset *Urdu Sarcastic Tweets Dataset* (by shumailakhan).
2. `S2`: attach the same dataset and S1's output.

**Transliteration:** self-contained. It uses the Dakshina dataset (`ur.romanized.rejoined.tsv`).

Every notebook saves its results to `results/*.json` as it goes, plus prediction CSVs, so an interrupted run can be resumed.

## Main settings

- **Specialists:**
  - XLM-R-large (`FacebookAI/xlm-roberta-large`), with the paper's hyperparameters for full-pool replication.
  - For curve runs: lr 1e-5, batch 16, at least 300 updates or 2 epochs (whichever is greater), best checkpoint on validation.
  - mT5-base for transliteration.
- **Generalist:** Qwen2.5-7B-Instruct in 4-bit NF4.
  - Uses the paper's system prompts, few-shot examples and JSON parser.
  - Two decoding modes: *sampled* (temperature 0.6, top-p 0.9) and *scored*, which compares label probabilities and so is never unparsable.
- **Metrics:**
  - Macro-F1 over the real classes, plus the paper-style score that counts unparsable outputs as an extra class.
  - SacreBLEU for transliteration.
- **Significance:** paired bootstrap over test examples, with a 95% confidence interval.
- **Seeds:** 42 for all tasks, and 42–44 for topic classification.

## Reference

S. Arif, A. H. Azeemi, A. A. Raza, and A. Athar, "Generalists vs. Specialists: Evaluating Large Language Models for Urdu," *Findings of EMNLP 2024*, pp. 7263–7280. Code and data: https://github.com/sameearif/Generalists-vs-Specialists
