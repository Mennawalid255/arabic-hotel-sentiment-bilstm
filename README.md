# Arabic Hotel Review Sentiment Analysis with a Single-Layered BiLSTM

Deep Learning course project

## 1. Project Overview
We re-implement the model of a published paper (a single-layered BiLSTM for binary sentiment classification) and apply it to a different dataset of the same task: Arabic hotel reviews (HARD). We compare our results with the paper's results and with a simple baseline (a single unidirectional LSTM layer), and explain the differences.

## 2. The Paper
- **Title:** Sentiment Classification Using a Single-Layered BiLSTM Model
- **Authors:** Zabit Hameed and Begonya Garcia-Zapirain
- **Venue / year:** IEEE Access, vol. 8, pp. 73992-74001, 2020
- **DOI:** 10.1109/ACCESS.2020.2988550
- **Task:** binary sentiment classification (positive / negative) of movie reviews
- **Paper's datasets:** MR (10,662 reviews), IMDb (50,000 reviews), SST2 (9,613 reviews)
- **Model:** Input -> Embedding (300-d GloVe) -> one BiLSTM layer (16 units) -> global max pooling + global average pooling -> concatenate -> sigmoid output
- **Training approach:** 10-fold cross-validation for MR and IMDb, train/validation/test split for SST2

### The paper's results
| Dataset | Accuracy (%) | F1 (%) |
|---|---|---|
| MR | 80.50 | 80.495 |
| IMDb | 90.585 | 90.580 |
| SST2 | 85.78 | 85.775 |

## 3. Our Dataset

The balanced subset of **HARD (Hotel Arabic-Reviews Dataset)**: Booking.com hotel reviews in Modern Standard and dialectal Arabic.

- **Link:** https://github.com/elnagara/HARD-Arabic-Dataset
- **Citation:** Elnagar, A., Khalifa, Y. S., & Einea, A. (2018). Hotel Arabic-reviews dataset construction for sentiment analysis applications. In *Intelligent Natural Language Processing: Trends and Applications* (pp. 35–52). Springer.
- **Samples:** 93,700 originally; 91,783 after removing duplicates and conflicting labels
- **Classes:** negative = 0 (ratings 1–2), positive = 1 (ratings 4–5); no neutral reviews

Split 80/10/10, stratified by label, seed 42. No cleaned text appears in more than one set.

| Split      | Reviews | Negative | Positive | Mean words | Median words |
|------------|--------:|---------:|---------:|-----------:|-------------:|
| Training   |  73,426 |   36,869 |   36,557 |       18.8 |           13 |
| Validation |   9,178 |    4,609 |    4,569 |       19.1 |           13 |
| Test       |   9,179 |    4,609 |    4,570 |       19.1 |           13 |

## 4. Preprocessing

### Raw text inspection

No missing values or empty reviews.

| Feature                           | Reviews affected |  Share |
|-----------------------------------|-----------------:|-------:|
| Diacritics                        |           15,359 | 16.39% |
| Digits                            |            6,904 |  7.37% |
| Repeated characters (3 or more)   |            3,701 |  3.95% |
| Tatweel                           |              165 |  0.18% |
| Latin letters, emoji, URLs        |                0 |     0% |

### Duplicates and conflicting labels

Texts with both labels were removed completely; one copy of each exact duplicate was kept. This was done before and after cleaning.

| Step                                | Rows removed | Rows left |
|-------------------------------------|-------------:|----------:|
| Raw data                            |            – |    93,700 |
| Conflicting raw texts (7 texts)     |           51 |    93,649 |
| Exact raw duplicates                |        1,611 |    92,038 |
| Conflicting cleaned texts (6 texts) |           13 |    92,025 |
| Cleaned duplicates                  |          242 |    91,783 |

### Text cleaning

1. Remove URLs.
2. Remove diacritics and tatweel.
3. Keep only Arabic letters and spaces (removes digits and punctuation).
4. Normalize hamza/madda forms of alef to bare alef, alef maqsura to yaa, and hamza on waw or yaa to waw or yaa.
5. Reduce characters repeated 3 or more times to 2.
6. Collapse extra spaces.

Taa marbuta is kept (training token coverage in FastText: 94.45% kept vs 94.41% normalized). Stop words are kept, which preserves negation.

### Tokenization and embeddings

- Tokenizer fitted on the **training set only**: 142,362 words found, limited to 30,000 indices (0 = padding, 1 = unknown word).
- Sequence length 53 (95th percentile of training lengths; 5.0% of training reviews truncated), with post padding and truncation.
- Unknown-word rate: 9.15% train, 10.59% validation, 10.51% test.
- 30,000 × 300 matrix from FastText `cc.ar.300`: 22,697 of 29,998 words matched (75.7%). Unmatched words are initialized randomly; the padding row is zeros.

## How to run

Requirements: Python 3.12, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `tensorflow`.

1. Put the reviews in `../data/processed/balanced-reviews.csv`, relative to the notebooks (comma-separated, UTF-8).
2. Put `cc.ar.300.vec.gz` (Arabic vectors from fasttext.cc) in `../embeddings/`.
3. Run `02_preprocessing.ipynb` (Restart & Run All). It saves the splits, tokenizer, config and embedding matrix.
4. Run `03_split_baseline_completed.ipynb` from the same folder. It trains the LSTM baseline, or loads it if training already finished, and reports validation results.
5. For the final test scores, set `RUN_TEST = True` in that notebook.

## 5. Model and Hyperparameters
Architecture (same as the paper): Input -> Embedding (300-d, dropout 0.3, L2 0.001) -> BiLSTM (16 units, dropout 0.3, recurrent dropout 0.3, L2 0.001) -> Global max pooling and global average pooling -> Concatenate -> Dense (1, sigmoid).

| Setting | Paper | Ours |
|---|---|---|
| Embedding | 300-d GloVe (English) | 300-d pretrained Arabic FastText embeddings (cc.ar.300) |
| BiLSTM units | 16 | 16 |
| Pooling | Global max + global average | Global max + global average |
| Output | 1 unit, sigmoid | 1 unit, sigmoid |
| Loss | Binary cross-entropy | Binary cross-entropy |
| Optimizer | RMSprop | RMSprop |
| Learning rate | 0.0001 | 0.0001 |
| Batch size | 64 | 64 |
| Dropout | 0.3 (Embedding, BiLSTM, recurrent) | 0.3 (Embedding, BiLSTM, recurrent) |
| L2 regularization | 0.001 (Embedding, BiLSTM) | 0.001 (Embedding, BiLSTM) |
| Max length | 40 (MR), 400 (IMDb), 45 (SST2) | [chosen on validation] |
| Epochs | 70 (MR), 45 (IMDb), 70 (SST2) | [chosen on validation] |
| Training approach | 10-fold CV (MR, IMDb), train/val/test (SST2) | One stratified train/val/test split |

**Changes from the paper and the reasons:**
- Arabic pretrained embeddings replace English GloVe, because GloVe does not cover Arabic.
- Arabic preprocessing replaces English stopword removal and lowercasing, because the data is Arabic.
- One fixed train/validation/test split replaces 10-fold cross-validation, so tuning uses the validation set only and the test set is used once.
- The vocabulary is built from the training set only, to avoid leakage.
- Maximum length and number of epochs are chosen on the validation set for HARD. [Any other change: write it here with the reason.]

**Baseline:** one unidirectional LSTM layer (16 units) on the same embedding, split and preprocessing.


Per-class precision, recall and F1 and the confusion matrix for our model and the baseline are in `notebooks/05_evaluation.ipynb`. Training and validation curves are in `notebooks/04_train_main_model.ipynb`.

**Short discussion:** [why our results differ from the paper's: Arabic vs. English, hotel vs. movie reviews, dialects, Arabic embeddings vs. GloVe, single split vs. cross-validation]

## 6. Repository Structure
```
├── README.md
├── requirements.txt
├── .gitignore
├── data/            dataset link and download steps
├── notebooks/       one notebook per member's part
└── app/             demo app (bonus)
```

| Notebook | Content |
|---|---|
| `01_paper_model.ipynb` | The paper's model architecture |
| `02_preprocessing.ipynb` | Cleaning, tokenizer, vocabulary, padding, train/validation/test split and embedding matrix |
| `03_split_baseline.ipynb` | The baseline training|
| `04_train_main_model.ipynb` | Training the main model, checkpoints, curves |
| `05_evaluation.ipynb` | Test evaluation, confusion matrix, per-class metrics |
| `06_experiments_analysis.ipynb` | Validation experiments and error analysis |
| `07_bonus_improvement.ipynb` | Improved model (bonus) |

## 7. How to Run
1. Clone the repository: `git clone [repo-url]`
2. Install the libraries: `pip install -r requirements.txt`
3. Download `balanced-reviews` from the HARD repository (link above) and put it in `data/`.
4. Download the Arabic embedding file: [(https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz)].
5. Run the notebooks in this order: `01` to `07` (each notebook uses the files saved by the previous ones; run all cells from top to bottom).
6. Demo app (bonus): `[streamlit run app/app.py | python app/app.py]`
