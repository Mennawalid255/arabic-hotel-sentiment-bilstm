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
We use the balanced subset of HARD (Hotel Arabic-Reviews Dataset), which contains hotel reviews collected from Booking.com in Modern Standard and dialectal Arabic.
•	Link: github.com/elnagara/HARD-Arabic-Dataset
•	Citation: Elnagar, A., Khalifa, Y. S., & Einea, A. (2018). Hotel Arabic-reviews dataset construction for sentiment analysis applications. In Intelligent Natural Language Processing: Trends and Applications (pp. 35–52). Springer.
•	Number of samples: 93,700 reviews originally; 91,783 after removing duplicates and conflicting labels.
•	Classes: 2. Negative (label 0, ratings 1–2) and positive (label 1, ratings 4–5). There are no neutral (rating 3) reviews.
The data was split 80/10/10 into training, validation and test sets, stratified by label, with random seed 42. No cleaned text appears in more than one set.
Split	Reviews	Negative	Positive	Mean words	Median words
Training	73,426	36,869	36,557	18.8	13
Validation	9,178	4,609	4,569	19.1	13
Test	9,179	4,609	4,570	19.1	13
Total	91,783	46,087	45,696		


## 4. Preprocessing
- Load the original `balanced-reviews` file (TSV/CSV).
- Remove missing values and duplicate reviews.
- Arabic text cleaning: remove diacritics, tatweel and punctuation, normalize alef / yaa / taa marbuta, reduce repeated letters, remove Arabic stopwords (keeping negation words).
- Tokenize, and build the vocabulary from the **training set only** (no leakage).
- Convert reviews to index sequences, then pad or truncate to a fixed maximum length: [chosen from review-length statistics and validation accuracy].
- Build the embedding matrix from pretrained 300-d Arabic word vectors: [AraVec / fastText, to be chosen].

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
| `02_preprocessing.ipynb` | Cleaning, tokenizer, vocabulary, padding, embedding matrix |
| `03_split_baseline.ipynb` | Train/validation/test split and the baseline |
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
