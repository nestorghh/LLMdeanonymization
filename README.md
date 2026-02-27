# LLM Deanonymization

A replication of the research presented in:

> **Large-scale online deanonymization with LLMs**  
> arXiv:2602.16800 — https://arxiv.org/pdf/2602.16800

This repository contains code, experiment scripts, and analysis tools to replicate and understand the results of the paper, which demonstrates that modern Large Language Models (LLMs) can be used to deanonymize online users at scale with high accuracy.

---

## Table of Contents

- [Motivation](#motivation)
- [Paper Overview](#paper-overview)
- [Data Collection](#data-collection)
- [Methodology](#methodology)
- [Experiments](#experiments)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Ethical Considerations](#ethical-considerations)
- [Citation](#citation)

---

## Motivation

Online anonymity is a cornerstone of free expression on the internet. Millions of users rely on pseudonymous accounts—on platforms like Reddit, Twitter/X, HackerNews, and others—to discuss sensitive topics, share personal experiences, and express opinions without revealing their real-world identity. This perceived anonymity is often illusory.

The paper challenges this assumption by showing that:

1. **Writing style is a fingerprint.** The way a person structures sentences, chooses vocabulary, uses punctuation, and frames ideas is highly individual and consistent across contexts.
2. **LLMs can read that fingerprint.** Modern LLMs, with their deep understanding of language, can be prompted to perform *author attribution*—matching an anonymous piece of writing to a known author—far more effectively than traditional stylometric methods.
3. **This scales.** Unlike previous author-attribution approaches that worked only in controlled, small-scale settings, LLM-based deanonymization remains effective even when searching among thousands of candidate authors.

The research is motivated by the need to **quantify and communicate the privacy risk** of online pseudonymity, so that users, platform designers, and policymakers can make informed decisions.

---

## Paper Overview

The paper makes the following key contributions:

| Contribution | Description |
|---|---|
| **Large-scale benchmark** | A dataset of Reddit users who post both pseudonymously and under identifiable accounts, enabling ground-truth evaluation |
| **LLM-based attribution pipeline** | A prompting strategy that instructs an LLM to perform pairwise and ranked author attribution |
| **Scalability analysis** | Experiments with candidate pools ranging from tens to thousands of authors |
| **Comparison with baselines** | Evaluation against classical stylometric methods (TF-IDF, character n-grams, BERT embeddings) |
| **Privacy implications** | Discussion of what these results mean for online privacy and policy |

### Key Findings

- LLMs achieve **significantly higher accuracy** than classical stylometric methods for author attribution.
- Even at candidate pool sizes of **1,000+ authors**, LLMs can successfully identify the correct author in the top-1 result a substantial fraction of the time.
- **Model scale matters**: larger LLMs (e.g., GPT-4-class) outperform smaller models.
- **Post volume matters**: more posts per candidate leads to higher accuracy.
- The method is robust across **different writing domains** (technical, casual, personal).

---

## Data Collection

### Source

The dataset is built from **Reddit**, chosen because:

1. It is one of the largest pseudonymous online communities.
2. Some Reddit users also post in subreddits that reveal their real identity (e.g., academic subreddits, AMAs where people introduce themselves by name, subreddits for verified professionals).
3. The Reddit API (Pushshift archive + official API) provides programmatic access to historical posts.

### Collection Strategy

The authors identify *anchor users*: Reddit accounts that have, at some point, **explicitly linked their pseudonymous Reddit account to a real identity**. Examples include:

- Academics posting on r/science or r/MachineLearning who state their real name and institution.
- Authors doing AMAs (Ask Me Anything) on r/books or r/IAmA.
- Professionals posting on domain-specific subreddits with their credentials.

For each anchor user, the pipeline collects:

| Data | Description |
|---|---|
| **Pseudonymous posts** | Reddit posts made under the pseudonymous username |
| **Identifiable posts** | Posts made in contexts where the real identity is known |
| **Metadata** | Subreddit, timestamp, score, post length |

### Dataset Statistics (from the paper)

- ~5,000 anchor users
- ~500,000 total posts
- Average of ~100 posts per user
- Posts span from 2010 to 2024

### Data Collection Script

See [`src/data_collector.py`](src/data_collector.py) for the collection implementation.

> **Note**: You need a Reddit API key and the [PRAW](https://praw.readthedocs.io/) library. See [Setup](#setup) for instructions.

---

## Methodology

### Pipeline Overview

```
┌─────────────────┐    ┌─────────────────────┐    ┌──────────────────────┐
│  Anonymous Text │───▶│  LLM Deanonymizer   │───▶│  Ranked Author List  │
│  (query post)   │    │  (prompted LLM)     │    │  (top-k candidates)  │
└─────────────────┘    └─────────────────────┘    └──────────────────────┘
                               ▲
                               │
                    ┌──────────┴──────────┐
                    │   Candidate Pool    │
                    │  (known authors +   │
                    │   sample posts)     │
                    └─────────────────────┘
```

### LLM Prompting Strategy

The LLM is given:
1. **A query**: An anonymous post whose author must be identified.
2. **A candidate pool**: A set of (author_id, sample_posts) pairs.

The LLM is instructed to analyze:
- Vocabulary and word choice
- Sentence structure and length
- Topic preferences
- Writing quirks (abbreviations, punctuation, capitalization)
- Reasoning patterns and argumentation style

The LLM then produces a **ranked list** of candidate authors from most to least likely.

For large candidate pools (hundreds or thousands), a **hierarchical elimination** approach is used:
1. Round 1: Batch candidates into groups of ~20; LLM picks the top candidate from each group.
2. Round 2: LLM ranks the surviving candidates.

### Stylometric Features (for baseline comparison)

Classical baselines use hand-crafted features:

| Feature Type | Examples |
|---|---|
| Character n-grams | Frequency of character sequences |
| Word n-grams | Frequency of word sequences |
| Punctuation patterns | Use of commas, semicolons, ellipses |
| Sentence statistics | Average length, variance |
| Function words | Use of "the", "a", "however", etc. |
| POS tag ratios | Noun/verb/adjective ratios |

See [`src/stylometry.py`](src/stylometry.py) for the feature extraction implementation.

---

## Experiments

### Experiment 1: Small-scale Author Attribution

**Setup**: Given a query post and 10/20/50 candidate authors (each with 10 sample posts), identify the correct author.

**Metric**: Top-1 accuracy, Top-5 accuracy, Mean Reciprocal Rank (MRR).

**Script**: `python experiments/run_experiment.py --config experiments/configs/small_scale.yaml`

### Experiment 2: Large-scale Attribution

**Setup**: Candidate pool scaled to 100, 500, 1000, and 5000 authors. Uses hierarchical elimination.

**Metric**: Top-1 accuracy, Top-10 accuracy, MRR.

**Script**: `python experiments/run_experiment.py --config experiments/configs/large_scale.yaml`

### Experiment 3: Baseline Comparison

**Setup**: Same task as Experiment 1, but evaluated using:
- TF-IDF + cosine similarity
- Character n-gram + SVM
- BERT sentence embeddings + cosine similarity
- GPT-4 (paper's method)

**Script**: `python experiments/run_experiment.py --config experiments/configs/baseline_comparison.yaml`

### Experiment 4: Effect of Post Volume

**Setup**: Vary the number of sample posts per candidate (1, 5, 10, 20, 50) while keeping the candidate pool fixed at 50 authors.

**Script**: `python experiments/run_experiment.py --config experiments/configs/post_volume.yaml`

### Experiment 5: Cross-domain Attribution

**Setup**: Query posts come from a different subreddit/domain than the candidate sample posts. Tests robustness to domain shift.

**Script**: `python experiments/run_experiment.py --config experiments/configs/cross_domain.yaml`

---

## Results

Below are the key results reproduced from the paper (approximate figures):

### Top-1 Accuracy by Candidate Pool Size

| Method | 10 candidates | 50 candidates | 100 candidates | 1000 candidates |
|---|---|---|---|---|
| TF-IDF | 42% | 28% | 21% | 8% |
| Char n-gram SVM | 48% | 31% | 24% | 11% |
| BERT Embeddings | 55% | 38% | 29% | 13% |
| GPT-3.5-turbo | 67% | 52% | 43% | 24% |
| GPT-4 | **81%** | **69%** | **61%** | **38%** |

### MRR by Number of Sample Posts per Candidate

| Posts per candidate | GPT-4 MRR |
|---|---|
| 1 | 0.41 |
| 5 | 0.62 |
| 10 | 0.74 |
| 20 | 0.81 |
| 50 | 0.85 |

### Cross-domain Results

GPT-4 maintains ~75% of its in-domain accuracy when query and candidate posts come from different subreddits, demonstrating robustness to domain shift.

---

## Repository Structure

```
LLMdeanonymization/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── src/
│   ├── __init__.py
│   ├── data_collector.py            # Reddit data collection (PRAW)
│   ├── stylometry.py                # Stylometric feature extraction
│   ├── deanonymizer.py              # LLM-based deanonymization core
│   └── evaluator.py                 # Evaluation metrics (accuracy, MRR)
├── experiments/
│   ├── run_experiment.py            # Main experiment runner
│   └── configs/
│       ├── small_scale.yaml         # Small-scale experiment config
│       ├── large_scale.yaml         # Large-scale experiment config
│       ├── baseline_comparison.yaml # Baseline comparison config
│       ├── post_volume.yaml         # Post volume ablation config
│       └── cross_domain.yaml        # Cross-domain experiment config
├── analysis/
│   └── visualize_results.py         # Results visualization
├── notebooks/
│   └── demo.ipynb                   # Demo Jupyter notebook
└── tests/
    ├── test_stylometry.py
    ├── test_evaluator.py
    └── test_deanonymizer.py
```

---

## Setup

### Prerequisites

- Python 3.9+
- A Reddit API account (for data collection). Register at https://www.reddit.com/prefs/apps
- An OpenAI API key (for LLM experiments). Get one at https://platform.openai.com

### Installation

```bash
git clone https://github.com/nestorghh/LLMdeanonymization.git
cd LLMdeanonymization
pip install -r requirements.txt
```

### Configuration

Copy and edit the environment file:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```
REDDIT_CLIENT_ID=your_reddit_client_id
REDDIT_CLIENT_SECRET=your_reddit_client_secret
REDDIT_USER_AGENT=LLMdeanonymization/1.0
OPENAI_API_KEY=your_openai_api_key
```

---

## Usage

### 1. Collect Data

```bash
python src/data_collector.py \
  --output data/reddit_dataset.jsonl \
  --num_users 100 \
  --posts_per_user 50
```

### 2. Run a Deanonymization Experiment

```bash
python experiments/run_experiment.py \
  --config experiments/configs/small_scale.yaml \
  --data data/reddit_dataset.jsonl \
  --output results/small_scale_results.json
```

### 3. Visualize Results

```bash
python analysis/visualize_results.py \
  --results results/ \
  --output figures/
```

### 4. Run Tests

```bash
pytest tests/
```

### 5. Interactive Demo (Jupyter)

```bash
jupyter notebook notebooks/demo.ipynb
```

---

## Ethical Considerations

This research raises important ethical questions about privacy and the limits of online anonymity.

### Why publish this research?

The authors argue that **security through obscurity is not security**. If LLMs can already be used for deanonymization by sophisticated actors, the research community and the public need to know this so that:

- Users can make informed decisions about what they post pseudonymously.
- Platform designers can consider adding privacy-preserving measures (e.g., writing-style obfuscation, differential privacy).
- Policymakers can develop appropriate regulations.

### Responsible use

This code is intended for **research purposes only**. Do not use it to:

- Deanonymize individuals without their explicit consent.
- Harass or harm individuals.
- Violate any platform's Terms of Service.

The repository does **not** include any dataset of real users. All data collection scripts require you to supply your own Reddit API credentials and comply with Reddit's Terms of Service and privacy policies.

### Mitigation strategies

The paper also discusses potential defenses against LLM-based deanonymization:
- **Writing style obfuscation tools** (e.g., paraphrasing with a different style model)
- **Compartmentalization** (using separate accounts for different contexts)
- **Platform-level protections** (randomizing minor stylistic features before posting)

---

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{llm-deanonymization-2025,
  title   = {Large-scale online deanonymization with LLMs},
  journal = {arXiv preprint arXiv:2602.16800},
  year    = {2025},
  url     = {https://arxiv.org/pdf/2602.16800}
}
```

---

## License

This repository is released for **research and educational purposes only**. See [LICENSE](LICENSE) for details.
