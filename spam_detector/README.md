# AI Spam Email Detector

Reads your Gmail inbox, cleans each email with **BFS + DFS search**, and
classifies it as spam or not with **Naive Bayes + Logistic Regression**.

## Files
| File | What it does |
|---|---|
| `cleaning.py` | BFS decodes disguised words (`fr33` → `free`), DFS splits joined words (`clickhere` → `click here`) |
| `train.py` | Loads dataset, cleans, TF-IDF, trains + evaluates both models, saves to `models/` |
| `detector.py` | Loads saved models and classifies one email |
| `mail_reader.py` | Connects to Gmail with IMAP and reads emails |
| `app.py` | Streamlit dashboard (Live Inbox, Check Email, Search Demo, Model Report) |

## Setup
```
pip install -r requirements.txt
```

### 1. Dataset
`data/sample_emails.csv` is a small sample (400 emails) so the project runs straight away.
For real results, download a spam email dataset from Kaggle (search "spam email dataset",
e.g. `emails.csv` with columns `text, spam`) and save it as `data/emails.csv`.
The SMS `spam.csv` (columns `v1, v2`) also works.

### 2. Train (once)
```
python train.py
```

### 3. Gmail (once)
1. Make a new Gmail account for the project.
2. Turn on 2-Step Verification (Google Account → Security).
3. Create an App Password (Google Account → Security → App passwords).
4. Copy `.env.example` to `.env` and fill in the address and app password.

### 4. Run
```
streamlit run app.py
```

## Quick tests
```
python cleaning.py      # BFS/DFS demo in the terminal
python detector.py      # classify two test emails
python mail_reader.py   # print your 5 latest emails
```
