# Fake News Detection

[![CI](https://github.com/kambooo/fake_news_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/kambooo/fake_news_detection/actions/workflows/ci.yml)

A web application that classifies English news articles as **FAKE** or **REAL** using four classical machine-learning models (TF-IDF + Logistic Regression, calibrated Linear SVM, Random Forest, calibrated Complement Naive Bayes) and, optionally, two neural networks: a BiLSTM trained from scratch and a fine-tuned DistilBERT transformer. It explains each prediction with the terms that pushed the model, compares all models on one article, logs every prediction to PostgreSQL and shows analytics over that history.

> The models learn the **writing style** of their training data, not facts. A prediction is a statistical signal, not a fact check.

An optional **claim check** is a second, separate signal: it picks the factual claims of an article, looks for evidence on Wikipedia (and in published fact-checks, if a Google Fact Check Tools key is set) and lets a natural language inference model judge each claim SUPPORTED, CONTRADICTED or NOT ENOUGH EVIDENCE. It is never combined with the style models into one score. It runs only when the user asks for it: on the Claim check page, with **Check claims** under a prediction, or through the API (`POST /verify-claims`).

- **Backend:** FastAPI, SQLAlchemy 2, PostgreSQL, scikit-learn; optionally PyTorch + Hugging Face Transformers (`backend/`)
- **Frontend:** React 19, Vite, Tailwind CSS v4, Recharts (`frontend/`)
- **Documentation:** [architecture documentation](docs/ARCHITECTURE.md) (requirements, architecture, method, results, limitations), [API reference](docs/API.md), [user manual](docs/USER_MANUAL.md), [demo](docs/DEMO.md) (prepared articles with the expected output of both signals)

## Features

| Page | What it does |
|---|---|
| Predict | Classify an article with one model; shows P(unreliable-source style), the model's probability of FAKE, and the top contributing terms; then optionally checks the article's claims |
| Compare | Runs every model on the same article: verdict, P(unreliable-source style) and processing time per model, plus agreement; each result is saved, marked as a comparison |
| Explainability | Explains one article with any model (highlighted words, not saved) and shows the terms each model weights most overall |
| Claim check | Optional: checks an article's factual claims against Wikipedia, with a verdict and the evidence for each claim and the claims marked in the article; saved checks can be opened again or deleted |
| Dashboard | Totals, models available, FAKE/REAL share, model usage, model F1 and the latest predictions, filterable by date range and model, with a refresh button |
| Analytics | Daily FAKE/REAL counts, per-model breakdown and confidence bands, filterable by date range, model and source |
| History | Search, verdict/model/source filters, date sort and pagination; full-article view and single or full deletion with confirmation |
| Model performance | Test-set metrics (accuracy, precision, recall, F1, ROC-AUC, Brier score, confusion matrix, timing), comparison charts, the cross-dataset experiment and the scores on statements rated by PolitiFact (LIAR) |
| About | Datasets, preprocessing, evaluation method, the claim check and limitations |

Light and dark themes are available; chart colours are colour-blind safe.

## Data and results

The served models are trained on two datasets combined:

- **ISOT Fake News** (`backend/data/Fake.csv`, `True.csv`): 38,302 unique articles after cleaning and deduplication.
- **WELFake** (Verma et al., 2021, CC BY 4.0): 23,884 articles that are **not** already in ISOT. It is downloaded separately (see below) and is not committed.

Each dataset is split 80/20 (stratified, `random_state=42`) and the train splits are concatenated. Results on the combined test set of 12,438 articles:

| Model | Accuracy | F1 (FAKE) | F1 on ISOT test | F1 on WELFake test |
|---|---|---|---|---|
| DistilBERT (fine-tuned, optional) | 0.986 | 0.984 | 0.993 | 0.969 |
| Logistic Regression | 0.938 | 0.930 | 0.953 | 0.896 |
| Linear SVM (calibrated) | 0.936 | 0.930 | 0.957 | 0.888 |
| BiLSTM (optional) | 0.923 | 0.913 | 0.940 | 0.873 |
| Random Forest | 0.896 | 0.882 | 0.930 | 0.813 |
| Naive Bayes (calibrated) | 0.871 | 0.865 | 0.943 | 0.759 |

**What these numbers measure.** Both datasets label articles by publisher, not by checking each claim: in ISOT every REAL article is from Reuters and every FAKE one from a site flagged as unreliable. The scores therefore measure how well a model recognises those publishers' style on articles like the ones it was trained on, not how well it detects false claims. A classifier that sees only an article's stopwords, or six counts such as its length and number of exclamation marks, already reaches 92% or 83% accuracy on ISOT, and rewording the same facts in a tabloid style can flip a verdict (architecture documentation, §6 and §11).

Source-specific boilerplate (Reuters datelines, image credits, tweet embeds, newsletter footers, etc.) is stripped before training, because it identifies the class almost perfectly and would otherwise inflate the scores; negations ("not", "doesn't", and the apostrophe-less "doesn t" common in the fake articles) are kept. The cross-dataset experiment (Models page) shows that TF-IDF models trained on ISOT alone score 54–61% accuracy on unseen WELFake articles, close to the 56% of always answering REAL; the BiLSTM scores 56%, making the same mistake (most real articles from other outlets are labelled FAKE), and DistilBERT reaches 64% but mostly by answering REAL (F1 for FAKE 0.43). This is why the app uses combined training.

## Installation

Choose Docker (simplest; everything in containers) or a local setup on Windows or Linux. The trained models are in the repository (`backend/ml_models/`), so no training is needed. Afterwards, the [user manual](docs/USER_MANUAL.md) explains how to use the application.

### Option 1: Docker (Windows, Linux, macOS)

Requires Docker Desktop (Windows/macOS) or Docker Engine with the Compose plugin (Linux).

```bash
git clone https://github.com/kambooo/fake_news_detection.git
cd fake_news_detection
docker compose up --build
```

- Frontend: http://localhost:5173
- API: http://localhost:8000 (interactive documentation at `/docs`)

Stop with `Ctrl+C`, or `docker compose down` (add `-v` to delete the database volume as well). The database password defaults to `postgres`, which is acceptable only on your own machine (the database has no port outside the Compose network). Anywhere else, put `POSTGRES_PASSWORD=<your password>` in a `.env` file in the repository root (git-ignored) before the first start. PostgreSQL sets the password only when it creates the volume, so changing it later also needs `docker compose down -v`, which deletes the saved predictions. The backend container runs as an unprivileged user, not as root. The API URL is built into the frontend bundle; change the `VITE_API_URL` build argument in `docker-compose.yml` if the API is not on `localhost:8000`.

### Option 2: local setup on Windows

Requires Python 3.13, Node.js 22 or newer, PostgreSQL 17 and Git. With winget (in PowerShell):

```powershell
winget install Python.Python.3.13 OpenJS.NodeJS.LTS PostgreSQL.PostgreSQL.17 Git.Git
```

The PostgreSQL installer asks for a password for the `postgres` user; you need it below. Open a new terminal afterwards so the new programs are on `PATH`.

1. **Create the database** (the PostgreSQL `bin` folder, e.g. `C:\Program Files\PostgreSQL\17\bin`, must be on `PATH`, or use pgAdmin):

   ```powershell
   createdb -U postgres fake_news_db
   ```

2. **Backend** (PowerShell, from the repository folder):

   ```powershell
   cd backend
   py -3.13 -m venv venv
   venv\Scripts\Activate.ps1          # in cmd.exe: venv\Scripts\activate.bat
   pip install -r requirements.txt    # requirements-dev.txt adds the test tools
   copy .env.example .env             # then edit DATABASE_URL: set the postgres password
   uvicorn app.main:app --reload      # http://127.0.0.1:8000
   ```

   If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

3. **Frontend** (a second terminal):

   ```powershell
   cd frontend
   npm install
   npm run dev                        # http://localhost:5173
   ```

### Option 3: local setup on Linux

Requires Python 3.13, Node.js 22 or newer and PostgreSQL 17. Distribution packages may be older; use the official sources if needed ([python.org](https://www.python.org/downloads/) or pyenv, [nodejs.org](https://nodejs.org/) or nvm, and the [PostgreSQL apt/yum repository](https://www.postgresql.org/download/linux/)). Example for Debian/Ubuntu once the repositories are set up:

```bash
sudo apt install python3.13 python3.13-venv postgresql-17 nodejs git
```

1. **Create the database** and set a password for the `postgres` user:

   ```bash
   sudo -u postgres createdb fake_news_db
   sudo -u postgres psql -c "ALTER USER postgres PASSWORD 'choose-a-password';"
   ```

2. **Backend:**

   ```bash
   cd backend
   python3.13 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt    # requirements-dev.txt adds the test tools
   cp .env.example .env               # then edit DATABASE_URL: set the postgres password
   uvicorn app.main:app --reload      # http://127.0.0.1:8000
   ```

3. **Frontend** (a second terminal):

   ```bash
   cd frontend
   npm install
   npm run dev                        # http://localhost:5173
   ```

### Configuration

`backend/.env` holds the backend settings:

| Variable | Meaning |
|---|---|
| `DATABASE_URL` | PostgreSQL connection with the psycopg 3 driver, e.g. `postgresql://postgres:PASSWORD@localhost:5432/fake_news_db` |
| `CORS_ORIGINS` | Comma-separated frontend origins allowed to call the API |
| `LOG_LEVEL` | `DEBUG`, `INFO` (default), `WARNING` or `ERROR` |
| `CLAIM_CHECK_USER_AGENT` | Optional claim check: the User-Agent sent to Wikipedia. Add contact details (an e-mail address or URL), e.g. `ClaimCheck/0.1 (https://example.org; me@example.org)`: Wikimedia allows 200 requests per minute with them and 10 without, which makes a check several times slower |
| `FACTCHECK_API_KEY` | Optional claim check: a Google Fact Check Tools API key; without it only Wikipedia is searched |
| `CLAIM_CHECK_ENABLED` | `0` switches the claim check off (the tests do this) |
| `CLAIM_*` | Further claim-check settings, with their defaults in `backend/app/services/claims/config.py`: `CLAIM_NLI_DIR` (`nli`), `CLAIM_DEVICE` (`auto`, `cpu` or `cuda`), `CLAIM_CHECK_BUDGET_S` (90 s per article), `CLAIM_MAX_CLAIMS` (8), `CLAIM_TOP_PASSAGES` (5), `CLAIM_RETRIEVAL_TIMEOUT_S` (10), `CLAIM_CACHE_MAX_AGE_DAYS` (30), the thresholds `CLAIM_T_SUPPORT`, `CLAIM_T_CONTRADICT`, `CLAIM_T_RELEVANCE` (0.8 and 0.9, chosen on FEVER, and 0.5; FEVER chose 0.4 for the last, which lets passages about other subjects decide claims Wikipedia does not cover), `CLAIM_SEARCH` (`terms`, or `subject`), `CLAIM_CLEANUP` (`1`), `CLAIM_NUMBER_CHECK` (`show`, `decide` or `off`) and `CLAIM_INFORMAL` (`1`: a personal message is read without its framing, such as "my cousin told me that"; it never applies to the evaluation sets). `CLAIM_SEARCH=terms`, `CLAIM_CLEANUP=0`, `CLAIM_NUMBER_CHECK=off` and the thresholds 0.5, 0.7, 0.5 give back version 1.0 of the claim check |

The database tables are created and updated by Alembic migrations, which the API applies at startup (or run `alembic upgrade head` in `backend/`). On first start the backend downloads the NLTK English stopword list, which needs internet access once. The frontend calls `http://127.0.0.1:8000` unless `VITE_API_URL` is set.

### Checking the installation

- http://127.0.0.1:8000/health lists the loaded models; the four TF-IDF models should be there. `model_errors` lists `bilstm` and `distilbert` unless they are installed (see below). `claim_check` says whether the optional claim check is available and, if not, why, and `database` is `ok` when PostgreSQL answers.
- Open http://localhost:5173, paste an article on the Analyze page and click **Analyze article**. The result should appear and the History page should list it.

## Development

### Retraining

```bash
cd backend
python -m data.download_welfake    # 245 MB, checksum-verified, into data/external/
python -m train.tune               # optional: redo the hyperparameter search -> ml_models/tuning.json (~30 min)
python -m train.train_all          # trains all four models, writes ml_models/*.pkl and metrics.json
python -m train.cross_dataset      # optional: cross-dataset experiment -> ml_models/cross_dataset.json
python -m train.significance       # optional: confidence intervals, McNemar tests, calibration -> ml_models/significance.json
python -m data.download_liar       # optional: LIAR, 1 MB, checksum-verified, research use only, into data/external/liar/
python -m train.truth_eval         # optional: the models on PolitiFact-rated LIAR statements -> ml_models/truth_eval.json
```

Without WELFake, `train_all` falls back to ISOT only. Changing the preprocessing in `app/services/preprocessing.py` requires retraining. The four models' settings come from `train.tune`, which chooses them on a validation part of the training split (architecture documentation, §10); after a new search, copy its choices into the `train_*.py` scripts (a test checks that they match `tuning.json`) and retrain.

### Optional: DistilBERT

DistilBERT is a fifth model, served only when PyTorch and its fine-tuned weights are installed locally. The weights (269 MB) are not in the repository and not in the Docker image, so they must be trained once. Training needs an NVIDIA GPU and WELFake (see Retraining):

```bash
cd backend
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # CUDA build; skip on Linux
pip install -r requirements-dl.txt
python -m train.train_distilbert --setups B A C   # ~1.5 h on a GTX 1660; B alone ~45 min
```

Setup B (ISOT + WELFake) is the served model: it is saved to `ml_models/distilbert/` and added to `metrics.json`. Setups A and C only add DistilBERT's rows to `cross_dataset.json`. `--limit 2000` runs a short trial that saves nothing, and `--fp16` enables mixed precision (faster only on GPUs with tensor cores; 4.7 times slower on a GTX 1660). Restart the API afterwards; it then serves DistilBERT on the GPU if CUDA is available, otherwise on the CPU (about 60 ms per article). The frontend shows models the API has not loaded as "(not available)".

### Optional: BiLSTM

The BiLSTM is a sixth model: a recurrent neural network trained from scratch on the same articles, with no pretrained language knowledge. Like DistilBERT it is served only when PyTorch and its trained weights are installed locally; the weights (27 MB) are not in the repository and not in the Docker image. With the packages from the DistilBERT section and WELFake installed:

```bash
cd backend
python -m train.train_lstm --setups B A C   # ~22 min on a GTX 1660, most of it preparing the data; training B ~4 min
```

Setup B (ISOT + WELFake) is the served model: it is saved to `ml_models/bilstm/` and added to `metrics.json`, with its inference time on the CPU. Setups A and C only add the BiLSTM's rows to `cross_dataset.json`. `--limit 2000` runs a short trial that saves nothing. Restart the API afterwards; it serves the BiLSTM on the GPU if CUDA is available, otherwise on the CPU (about 26 ms per article).

### Optional: claim check

The claim check (`POST /verify-claims`) picks the factual sentences of an article, searches Wikipedia for evidence and lets a natural language inference (NLI) model judge each claim SUPPORTED, CONTRADICTED or NOT ENOUGH EVIDENCE. Nothing is trained. It needs PyTorch and transformers (as for DistilBERT), two pretrained models and NLTK's sentence data; the download script pins each model to a fixed revision:

```bash
cd backend
pip install -r requirements-dl.txt           # if not done for DistilBERT (for the CUDA build of torch, see above)
python -m data.download_claim_models         # NLI model (378 MB), sentence embedder (91 MB) and NLTK punkt_tab
python -m data.download_claim_models --xsmall    # optional: also the small NLI model (292 MB), for comparison
python -m data.download_claim_models --large     # optional: also the large NLI model (879 MB), for comparison
```

| Model | Licence | Trained on | Used for |
|---|---|---|---|
| [`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) | MIT | MultiNLI, FEVER-NLI, ANLI | Judging claim and evidence (`ml_models/nli/`) |
| [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Apache 2.0 | Over 1 billion sentence pairs | Ranking passages by similarity (`ml_models/embedder/`) |
| [`cross-encoder/nli-deberta-v3-xsmall`](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) | Apache 2.0 | SNLI, MultiNLI | Optional smaller NLI model (`ml_models/nli_xsmall/`; serve it with `CLAIM_NLI_DIR=nli_xsmall`) |
| [`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | MIT | MultiNLI, FEVER-NLI, ANLI, LingNLI, WANLI | Optional larger NLI model (`ml_models/nli_large/`; `CLAIM_NLI_DIR=nli_large`), compared on FEVER and not adopted (architecture documentation, §11) |

Restart the API afterwards; `/health` then shows `"claim_check": {"available": true, …}`, and the frontend enables the Claim check page and the **Check claims** button under a prediction (without the module, both say why it is unavailable). The models are not in the repository or the Docker image, so the Docker stack runs without the claim check (like DistilBERT), and CI tests it with stand-ins for the models and Wikipedia.

**What leaves the computer.** Each check sends search terms taken from the claims (names, a year or keywords) to Wikipedia, and, if `FACTCHECK_API_KEY` is set, the claims themselves to Google Fact Check Tools. The app runs a check only when the user asks for one. Answers are cached in `backend/data/cache/` (git-ignored) for 30 days, and older cached answers stand in when Wikipedia cannot be reached.

**Speed.** Wikimedia allows 10 requests a minute from clients without contact details in the `User-Agent` and 200 with them, and each claim needs 2. Set `CLAIM_CHECK_USER_AGENT` (see Configuration) to check new articles quickly. Measured on 3 articles with 8 claims each (`python -m train.claim_timing`, `ml_models/claim_timing.json`):

| Setting | Mean per article | Slowest |
|---|---|---|
| First check, 10 requests a minute (no contact details), GTX 1660 | 97 s | 104 s |
| Cached evidence, DeBERTa-v3-base (served), GTX 1660 | 1.4 s | 1.7 s |
| Cached evidence, DeBERTa-v3-base (served), CPU | 7.8 s | 9.0 s |
| Cached evidence, DeBERTa-v3-xsmall, GTX 1660 | 0.9 s | 1.1 s |
| Cached evidence, DeBERTa-v3-xsmall, CPU | 4.8 s | 5.5 s |
| Cached evidence, DeBERTa-v3-large, GTX 1660 | 2.5 s | 2.8 s |
| Cached evidence, DeBERTa-v3-large, CPU | 18.0 s | 20.2 s |

A check stops after 90 s; the claims left are marked as not checked, and checking the article again continues from the cache.

**What a verdict means.** A verdict points to evidence; it is not a fact-check. The support and contradiction thresholds and the other settings of version 1.1 were chosen on 300 claims of FEVER's development half (see FEVER below). The relevance threshold chosen there, 0.4, let wrong verdicts through on claims that Wikipedia does not cover: in articles about a fictional town, 7 of 40 claims got a verdict, which can only be wrong. The served threshold stays at 0.5, as in version 1.0, which gives 1 such verdict. On 300 claims of FEVER's test half, macro-F1 over the three verdicts is 0.594 (0.620 with the threshold of 0.4; version 1.0: 0.585). FEVER's claims are written from Wikipedia sentences, so these are best cases. On 40 claims about well-known facts the check decided 29, 27 of them correctly. On 9 fixed test articles in news style, each with one key claim, it got 4 key claims right, none wrong, and missed 5. In three news-agency-style articles that differ only in a true or a false key claim, every style model says REAL for all six versions, while the claim check judges five of the six key claims correctly and leaves the sixth undecided. `CLAIM_T_RELEVANCE=0.4` gives the threshold chosen on FEVER, and `CLAIM_T_SUPPORT=0.5`, `CLAIM_T_CONTRADICT=0.7` version 1.0's other thresholds. The NLI model can misread a passage, and [docs/API.md](docs/API.md#post-verify-claims) shows a real wrong CONTRADICTED for a true claim. Most claims in news articles get NOT ENOUGH EVIDENCE because Wikipedia does not cover them: 94% of the 599 claims of 100 test articles. Its verdicts on claims from news articles have not been checked by hand yet (see the evaluation below). Of 100 statements rated by PolitiFact (LIAR), 66 contained a claim to check and 38 led to a relevant Wikipedia passage, but only 6 got a verdict: the 3 SUPPORTED ones are rated true or mostly true, and the 3 CONTRADICTED ones barely true, false or pants on fire.

**Evaluation.** `train/eval_claims.py` writes one section of `ml_models/claim_check_eval.json` per part, with the served settings:

```bash
cd backend
python -m train.eval_claims --part sanity       # 40 claims about well-known facts, and 9 fixed test articles end to end (~11 min)
python -m train.eval_claims --part robustness   # the robustness articles and 3 true/false wire-style pairs (~7 min)
python -m train.eval_claims --part style        # after retraining the style models: only their scores in that part (no network)
python -m train.eval_claims --part news         # 100 test articles, live Wikipedia (~2.5 h); writes the review sheet
python -m train.eval_claims --part review       # reads the marked ml_models/claim_check_review.csv
python -m train.eval_claims --part liar         # 100 statements rated by PolitiFact (~15 min; python -m data.download_liar first)
```

The times are for a first run at 10 requests a minute. Wikipedia answers are kept in `backend/data/cache/eval/` (git-ignored), so a rerun with the same search terms reads the same evidence and sends no requests. The results of version 1.0 are kept in `ml_models/claim_check_v1/`. The news part writes up to 50 decided verdicts to `ml_models/claim_check_review.csv` (36 in the current run, all it decided) (semicolon-separated, so Excel opens it as columns); mark each as `correct`, `wrong` or `irrelevant` in the `mark` column, and `yes` in `time_mismatch` when a wrong CONTRADICTED comes from the article's age, then run the review part (`--marked-by` records who marked it). The current marks are not an independent review: 12 of 17 SUPPORTED and 1 of 19 CONTRADICTED verdicts correct (architecture documentation, §11).

**FEVER.** `train/eval_fever.py` measures the claim check on FEVER (Thorne et al., 2018), claims written from Wikipedia sentences and labelled SUPPORTS, REFUTES or NOT ENOUGH INFO, and writes `ml_models/fever_eval.json`. Every setting is chosen on `paper_dev`; `paper_test` is only scored with the chosen settings, and the tune part refuses test runs:

```bash
cd backend
python -m data.download_fever                                    # paper_dev, paper_test and the gold evidence texts (17 MB, sha256-checked)
python -m train.eval_fever --part oracle --split dev             # the NLI step alone on the gold evidence (GPU, no network, ~2 min)
python -m train.eval_fever --part pipeline --split dev           # 300 claims end to end with live Wikipedia (~1 h at 10 requests a minute)
python -m train.eval_fever --part analyze --run dev:1.0          # replays the stored verdicts, and the number check (offline)
python -m train.eval_fever --part rescore --run dev:1.0 --nli large    # another NLI model on the same passages
python -m train.eval_fever --part compare --run dev:1.1 --base dev:1.0   # paired bootstrap differences between two runs
python -m train.eval_fever --part tune --run dev:1.0             # the threshold grid on the dev records
python -m train.eval_fever --part override                        # the served dev and test runs replayed with the served thresholds
python -m train.eval_fever --part sentences --split dev           # a contradiction only if one of the passage's sentences contradicts too (offline; not adopted)
python -m train.eval_fever --part subject --split dev --match title_words   # a contradiction only from the claim's subject's page (offline; names and title_words, neither adopted)
```

A pipeline run is stored as `<split>:<version>`: `1.0` with `CLAIM_SEARCH=terms CLAIM_CLEANUP=0 CLAIM_NUMBER_CHECK=off`, `1.1` with the switches as version 1.1 was first built (subject search, number check deciding), and `1.1+<switch>=<value>` otherwise; the served settings are `1.1+search=terms,number_check=show`. The thresholds are not in the key: the served relevance threshold, 0.5, overrides the 0.4 that the tune part chose, and the override part records both on dev and test.

**Diagnosis.** `python -m train.diagnose_claims` shows how the claim check reached its verdicts. It takes a text (`--text`, `--file`), saved checks (`--check-id 1 2 3`, which also compares the verdicts with the saved ones) or the 9 fixed test articles of the sanity part (`--sanity-articles`, written to `ml_models/claim_diagnosis.json`). For every sentence it says whether it became a claim, and if not, why. For every claim it shows the search terms, the pages found, the candidate passages with their similarity, the NLI probabilities and the rule or threshold that decided the verdict. For a fixed article whose key claim is missed, it names the stage that fails (extraction, retrieval, the relevance filter or the NLI model) and shows what the right Wikipedia page, or the bare key claim, would have given. It runs the served pipeline and changes no verdict; the fixed articles are a test set, and nothing is tuned on them. With version 1.0, the three missed false numbers and dates failed at the search, not at the NLI model: the search terms are the sentence's capitalised words, so a dateline and incidental names steered the search away from the page about the claim's subject, and given that page, the model contradicts all three. Version 1.1's clean-up fixed two of them (architecture documentation, §11).

**Demo.** `python -m train.demo` runs seven prepared, synthetic articles through every loaded style model and the claim check and writes `ml_models/demo.json`, the expected output of both signals. It stores Wikipedia's answers in the API's own cache (`backend/data/cache/`), so afterwards the API checks these articles without internet access. [docs/DEMO.md](docs/DEMO.md) has the articles, the expected output and how to run the demo offline.

**Casual messages.** The style models learned how news sites write, so a true fact told casually ("my cousin reminded me last night that Mount Everest is the highest mountain on Earth … lol") is judged FAKE and a false one in a news agency's style REAL. `python -m train.casual_probe` measures this: 8 well-known facts, each as a wire report and as a casual message, in a true and a false version, through every loaded style model and the claim check (`ml_models/casual_probe.json`; synthetic texts). Every style model gives the true and the false version of a text nearly the same score; each calls 7 or 8 of the 8 true casual messages FAKE (the BiLSTM 5), DistilBERT with P ≥ 0.99. The API therefore marks such texts (`text_profile`, `app/services/text_profile.py`), the interface says the style verdict reflects informal wording there, and the claim check reads them without their personal framing: 12 of the 16 casual messages get the right verdict and none a wrong one, against none right before (the first-person rule skipped them). `python -m train.text_profile_check` measures how often the rule fires on the test splits' news articles: 66 of 12,438 (0.5%; `ml_models/text_profile_check.json`).

## Tests

```bash
cd backend && python -m pytest                       # 448 tests; temporary SQLite DB, no PostgreSQL needed
cd backend && python -m pytest tests/test_ml.py      # one file
cd backend && python -m pytest -k history            # tests whose name contains "history"
cd frontend && npm test                              # 123 tests, Vitest + Testing Library (jsdom)
cd frontend && npx vitest run src/pages/History.test.jsx
cd frontend && npm run lint
```

| Suite | File | What it checks |
|---|---|---|
| Backend | `tests/test_api.py` | Every endpoint: predictions for each model, validation errors, comparisons saved per model, history search/filters/sort/pagination/detail/delete, statistics and analytics against hand-computed numbers, `/models` with the LIAR results (no statement texts, scored with the served models), `/health` with and without a database, CORS |
| Backend | `tests/test_ml.py` | Saved models are fitted TF-IDF pipelines; probabilities are valid; explanation weights reproduce each model's own score; evaluation metrics against a hand-computed example; deduplication and stratified split |
| Backend | `tests/test_preprocessing.py`, `test_explainer.py` | Dateline and boilerplate removal (markers go, surrounding sentences stay), negation handling, explanation directions, `/explain` and `/models/{model}/features` |
| Backend | `tests/test_transformer.py` | DistilBERT probabilities, explanation terms and signs, `/predict` and `/explain` with it (skipped unless DistilBERT is installed) |
| Backend | `tests/test_lstm.py` | BiLSTM tokenisation, vocabulary and encoding; with PyTorch, a tiny untrained network: valid probabilities that padding does not change, temperature, explanation terms, save and load, `/predict` with it and no global terms (no trained weights needed) |
| Backend | `tests/test_migrations.py` | Fresh and pre-migration databases upgrade (and downgrade) correctly, keeping existing rows |
| Backend | `tests/test_reliability.py` | Database failures give 503 and other errors 500 without leaking details; sessions are rolled back and closed; logs exclude query strings; API docs are served |
| Backend | `tests/test_significance.py` | Bootstrap resampling, McNemar p-values, Holm correction, calibration error and title matching against hand-computed values; the report's checks against `metrics.json` |
| Backend | `tests/test_claims_extract.py` | Claim extraction: kept and skipped sentences with their reasons, character offsets into the original text, reported speech, "told Reuters" keeps its words, the limit of 8 claims; the clean-up of version 1.1 (datelines with a hyphen or after a headline, findings, attributions followed by a clause, framing before a colon; hedged or negated frames kept) and version 1.0 without it; personal messages read without their framing, chat words and personal asides, only when the whole text is conversational |
| Backend | `tests/test_claims_retrieve.py` | Evidence retrieval with mocked HTTP (no network): Wikipedia search and pages, passage splitting and ranking, rate-limit pacing and the retry after HTTP 429, timeouts, the cache and its stale fallback, Fact Check results, a missing key, a key never shown in warnings; the subject search of version 1.1 (shouted words, the subject searched alone when no page has its title, the page read in full) and version 1.0's search |
| Backend | `tests/test_claims_verify.py` | The decision rule with a fake NLI model: thresholds, the relevance gate, conflicts, fact-check ratings in the valid direction only, the time limit, failing sources, no overall verdict |
| Backend | `tests/test_claims_api.py` | `/verify-claims` with fakes (result saved, listed, fetched, deleted), `503`, `504` and `422`, the `claim_check` key in `/health`, a number check that contradicts and says why, checks saved by version 1.0 read with its settings |
| Backend | `tests/test_eval_claims.py` | The claim-check evaluation without network: the sanity set's 20 true/false pairs and 9 fixed test articles (key sentence extracted, expected verdict, the summary of correct, wrong and missed), real-fact articles that differ only in the extracted key claim, the summaries (misses and wrong verdicts apart, shares, the time limit), a balanced and reproducible review sample, the review sheet written and read back with either separator, its marks counted with Wilson intervals (checked against published values) and who marked it recorded, unknown marks rejected, sections kept when one is rewritten, the LIAR sample (balanced, reproducible, half-true left out) and its summary per statement, without the statements' text, and the refresh of the style scores that keeps the claim-check results |
| Backend | `tests/test_claims_numbers.py` | The number check: lengths and temperatures converted and compared within their tolerances, years of the same past event, passages about another subject or naming something else before the value ignored, units not taken for names |
| Backend | `tests/test_eval_fever.py` | The FEVER evaluation on tiny made-up files: titles and sentences detokenised, gold evidence of SUPPORTS and REFUTES claims only, a balanced fixed sample, the scores, stored verdicts replayed with and without the number check, the threshold search, other parts' results kept, run keys, a pipeline record, no tuning on test runs; the sentence gate (only contradicting passages split, titled sentences, the stored run unchanged, the news review's verdicts by mark, test only after dev adopts it, the stored decision following its rule); the subject gate (pages matched by names and by title words, related pages, the adoption rule, the news review by mark, test only after dev adopts it) |
| Backend | `tests/test_diagnose_claims.py` | The claim-check diagnosis with a fake NLI model and a fake Wikipedia: the trace gives the served verdicts and records sentences, searches, pages, passages and NLI scores; the rule and threshold named for each verdict; the stage where a missed key claim fails and the what-ifs; version 1.1 reads the page a dateline hid; the results file without internal objects; saved checks read from the database |
| Backend | `tests/test_demo.py` | The demo: its articles are valid input whose key claims the extractor keeps, it reuses evaluated cases and pairs a negation, and its results file holds both signals for every article (fake NLI model and evidence) |
| Backend | `tests/test_tune.py` | The hyperparameter search on tiny data: the validation split is the neural scripts' 10% hold-out, a candidate differs from the training script's classifier only in the searched values, every candidate is scored and the lowest Brier score chosen, forests over the size limit are skipped; the training scripts use the values in `tuning.json` |
| Backend | `tests/test_truth_eval.py` | LIAR on small hand-made files: quotes kept, unknown ratings rejected, both label mappings, empty, conflicting, repeated and training-data statements dropped (also word for word inside an article), the "Says" prefix; the evaluation's metrics against scikit-learn, the baseline, per-rating scores, and the neural models given the lightly cleaned text |
| Backend | `tests/test_claims_models.py` | The downloaded models: label order read from the config, "safe" / "not safe" against one passage give opposite stances, the embedder ranks the relevant passage first (skipped unless the models are installed) |
| Backend | `tests/test_text_profile.py` | The news/conversational profile: wire, tabloid and blog articles are news; casual messages are conversational with the signals found; two signals needed, one is not enough; quotations, a late bare quote and "U.S." do not count; `/predict`, `/explain` and `/compare` return it |
| Backend | `tests/test_casual_probe.py` | The casual probe: every text profiled as its style and its key claim extracted; right/wrong/undecided/not extracted; a run with fakes that switches the informal reading off and back on |
| Frontend | `src/App.test.jsx` | Sidebar navigation to every page |
| Frontend | `src/pages/*.test.jsx` | Predict workflow and error messages, Compare, History (filters, search, paging, detail dialog, confirmed delete), Dashboard, Analytics filters, Explainability, Model performance (confidence intervals, McNemar table, calibration, LIAR results against the always-FAKE baseline), P(unreliable-source style) on every page that shows it, the claim check under a prediction and on its page (runs only when asked, progress, unavailable state, errors, saved checks opened and deleted) |
| Frontend | `src/components/*.test.jsx`, `src/toast/*.test.jsx` | Confirmation dialog (focus, Escape, focus trap), notifications, dot plot, highlighting, explanation, chart table view, theme, claim-check result (verdict counts, evidence, unsafe links not rendered, conflicts, warnings, the number check) |
| Frontend | `src/signals.test.js` | Reading the style verdict and the claim check together: REAL with a contradicted claim, FAKE with supported claims, both doubtful, agreement limited to the supported claims, nothing decided |
| Frontend | `src/format.test.js`, `src/claims.test.js` | Formatters (probabilities never shown as 0% or 100%, P(unreliable-source style) of a saved prediction, API error messages), claim marks by character offset (also after emoji), skipped-sentence reasons, safe links, durations, number checks in words |

GitHub Actions (`.github/workflows/ci.yml`) runs both test suites, the lint and the build on every push to master and every pull request, then builds the Docker Compose stack and checks that the models load, a prediction is saved to PostgreSQL and the frontend is served.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/predict` | `{text, model}` → prediction, probability, explanation; saved to history |
| POST | `/compare` | `{text}` → every model's result, processing time and agreement; saved with `source=compare` |
| GET | `/models` | Metrics, dataset statistics, cross-dataset results, confidence intervals and significance tests, results on LIAR's fact-checked statements, load status |
| GET | `/models/{model}/features?top_n=` | The terms a TF-IDF model weights most overall (404 for `bilstm` and `distilbert`) |
| POST | `/explain` | `{text, model, top_n}` → prediction with explanation; not saved |
| GET | `/history?page=&page_size=&q=&prediction=&model=&source=&start=&end=&sort=` | Saved predictions: search, filters, date range, date sort, pagination |
| GET | `/history/{id}` | One saved prediction with the full article |
| DELETE | `/history/{id}` | Delete one saved prediction |
| DELETE | `/history` | Delete all saved predictions |
| GET | `/stats`, `/model-stats` | Totals and counts per model |
| GET | `/analytics?start=&end=&model=&source=` | Daily counts, per-model breakdown, confidence bands |
| POST | `/verify-claims` | `{text}` → a verdict per claim with its evidence (optional claim check; asks Wikipedia); saved to `claim_checks` |
| GET | `/claim-checks?page=&page_size=` | Saved claim checks |
| GET, DELETE | `/claim-checks/{id}` | One saved claim check; delete it |
| GET | `/health` | Loaded models, load errors, the claim check's status and whether the database answers |

Request and response examples: [docs/API.md](docs/API.md). `model` is one of `logistic`, `svm`, `random_forest`, `naive_bayes`, `bilstm`, `distilbert` (503 if it is not installed). Article text must be 20–50,000 characters.

## Licence and data credits

- ISOT Fake News Dataset: Ahmed, Traore and Saad, University of Victoria.
- WELFake: Verma, Agrawal, Amorim and Prodan (2021), IEEE Transactions on Computational Social Systems, [doi:10.5281/zenodo.4561253](https://doi.org/10.5281/zenodo.4561253), CC BY 4.0.
