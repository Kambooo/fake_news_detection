# Work plan: claim checking and the remaining thesis work

This file is a work plan for Claude Code in the repository `Kambooo/fake_news_detection`.
Follow it phase by phase. It builds on the state at commit `e53dc63` (preprocessing
revision done, `preprocessing_v1/` kept, `bias_report.py` and `robustness.py` in place).

Deadline: the thesis defence is about 8 weeks away (mid-February 2027; the plan was
written on 16 December 2026). Code freeze is at the end of Phase 8: Phase 9 writes the
final numbers into the documents, so the code must not change under it. Everything after
Phase 9 is thesis writing.

Revised on 16 December 2026 after a review against the code: the statistics and the small
fixes from the second audit moved to a new Phase 1 (the later phases are renumbered), and
claim extraction, the decision rule, the evaluation, the UI and the CI handling were
tightened.

---

## 0. Why this work exists (read first)

The 5 served models classify **writing style**, not truth. Both training datasets label
articles by publisher (ISOT: REAL = Reuters only). `ml_models/robustness.json` shows it:
the Reuters-style absurd claim (case B1) gets P(FAKE) of 0.005 from DistilBERT and under
0.13 from every TF-IDF model, and negating a claim (B3 vs B4) does not reverse any verdict.
The thesis already says this honestly (§11, §16).

The main goal of this plan is a **claim-checking module**: a second, independent signal
that checks the article's factual claims against outside evidence with a natural language
inference (NLI) model, and answers per claim SUPPORTED / CONTRADICTED / NOT ENOUGH EVIDENCE.

Secondary goals: back up the existing results with confidence intervals and significance
tests (first, because they are cheap), complete the three-way comparison promised in the
concept document (the deep-learning model, a BiLSTM, is missing: `train_lstm.py` is
empty), evaluate on fact-checker-labelled data, and fix the small issues from the audits.

---

## 1. Ground rules (apply to every phase)

1. **Follow `CLAUDE.md`.** Its engineering rules, conventions and commands apply. In
   particular: inspect before editing, one phase at a time, verify and summarise changed
   files before moving on, keep docs numbers/test counts/UI labels in sync, state only
   verified results.
2. **Stop after each phase.** Show: files changed, tests run and their results, new
   numbers, open questions. Then wait for my OK before the next phase.
3. **Show a plan first** at the start of each phase (files to touch, new dependencies,
   anything risky) and wait for my OK.
4. **Branches.** One branch per phase (`feature/claims-backend`, `feature/claims-frontend`,
   ...). Commit with clear messages. Do not push or merge without asking me. CI runs on
   pushes to master and on pull requests only, so a phase branch is tested locally until
   it is merged.
5. **Never overwrite existing results.** Before anything rewrites `metrics.json`,
   `cross_dataset.json`, `robustness.json`, `bias_report.json` or a saved model, copy the
   current files to a versioned folder (same pattern as `ml_models/preprocessing_v1/`).
6. **Ask before**: any download over ~100 MB, any dataset or model whose licence you have
   not checked, any GPU training run longer than ~15 minutes, any change to the public
   API shape of existing endpoints, any retraining of the served models.
7. **Tests stay offline and CI stays green without PyTorch.** CI has no torch and no
   DistilBERT, and no test may call the network (Wikipedia, Google). Every new feature
   that needs torch, transformers or the network must be optional, exactly like
   DistilBERT: the API starts without it, `/health` reports it as unavailable, and the
   frontend shows "(not available)". Unit tests mock the network and the models. The CI
   smoke test checks `/health` exactly (`.github/workflows/ci.yml`: `models_loaded` must
   be the four TF-IDF models, `model_errors` may contain only `distilbert`): report a new
   module under its own key, and add any new optional model to that check.
8. **Honest numbers only.** If a result is worse than hoped, report it as it is. Never
   tune thresholds on a test set. Write down every choice that affects a number
   (label mappings, thresholds, sample sizes, seeds).
9. **No single "truth score".** The style score and the claim check are always shown as
   two separate signals. The claim check never writes FAKE/REAL into the `predictions`
   table and is never averaged with the style models.
10. **Environment.** Windows, Python 3.13 venv in `backend/venv`, GTX 1660 GPU (6 GB),
    run Vitest from PowerShell (see `CLAUDE.md`). Wikimedia requires a descriptive
    `User-Agent` header on API calls.
11. **Outside services only on request.** The claim check sends sentences of the user's
    article to Wikipedia (and to Google, if the Fact Check key is set). In the app it
    runs only when the user asks for it, never automatically, and the UI and
    `docs/USER_MANUAL.md` say which services receive the text.

---

## Phase 0. Reconnaissance (no code changes; done on 16 December 2026)

- Read `CLAUDE.md`, `README.md`, `docs/THESIS_ARCHITECTURE.md` (especially §3, §7, §11,
  §16–18), `app/main.py`, `services/model_manager.py`, `services/predictor.py`,
  `services/transformer_model.py`, `routes/prediction.py`, `schemas/prediction.py`,
  `train/robustness.py`, `tests/conftest.py`, `frontend/src/App.jsx`, `pages/Home.jsx`,
  `components/Layout.jsx`, `components/Verdict.jsx`, `format.js`, `theme/tokens.js`,
  `.github/workflows/ci.yml`, `backend/Dockerfile`, `docker-compose.yml`.
- Run the backend tests and the frontend lint/tests/build to confirm the starting state.
- Report: anything in this plan that conflicts with the code as it is, and your proposed
  package layout and dependency list for Phase 2.

Findings of the review and of Phase 0 (16 December 2026); the phases below include them:

- `ArticleText` exists in `schemas/prediction.py`; the next Alembic revision is `0003`;
  `tests/test_migrations.py` exists.
- The routes are synchronous `def` functions, so slow HTTP calls run in FastAPI's thread
  pool and do not block other requests.
- `requirements.txt` has no HTTP client; `httpx` is only in `requirements-dev.txt`.
- The CI smoke test checks the `/health` fields exactly (rule 7).
- `prepare_transformer_text` still deletes some words in ordinary prose (see 2.1).
- NLTK's `punkt_tab` sentence data is not installed locally and not downloaded in CI
  (see 2.1).
- `train/external.py` returns no WELFake titles (see Phase 1).
- The shared test client starts the full app, models included (see 2.7).
- The Home page's "Confidence" is the probability of the predicted class,
  max(P(FAKE), P(REAL)), not P(FAKE); History, Analytics and Dashboard store only
  `confidence`. `useModelStatus` reads only `models_loaded` and `model_errors`,
  `HighlightedText` marks words rather than character ranges, and `Verdict` knows only
  REAL/FAKE (see Phase 3).
- The concept document is not in the repository, and the thesis does not mention an LSTM
  anywhere yet (see Phase 5).

---

## Phase 1. Statistics and small fixes for the existing results (no retraining)

Done on 16 December 2026 (branch `feature/statistics`). The title-overlap counts are 35
ISOT and 166 WELFake: `significance.py` compares each test title with the training
titles of both datasets. Fitting the probe vectorizers inside the folds moved the probe
accuracies by less than 0.05 points, so the README and thesis numbers stayed the same.

Cheap, and it backs up the numbers the defence will ask about first (is SVM's 0.936
really better than logistic regression's 0.928?). Uses the saved models only.

- `train/significance.py` → `ml_models/significance.json`:
  - bootstrap 95% confidence intervals (1,000 resamples, fixed seed) for accuracy and F1
    per model and test set;
  - McNemar tests between every pair of models on the same test set, with Holm's
    correction over all the tests;
  - calibration: expected calibration error (10 bins), reliability-diagram data, and the
    number and share of errors made at ≥ 90% confidence (the second audit found 71 of
    DistilBERT's 129 WELFake errors there);
  - the scores without the near-duplicates (cosine ≥ 0.9) and without the test articles
    whose title also occurs in the training split (34 ISOT, 155 WELFake).
    `train/external.py` drops the WELFake titles: keep the column (the split uses only
    text and label; check row by row that it does not change).
- `/models` serves `significance.json` under a `significance` key (approved on
  16 December 2026, rule 6).
- Models page: the intervals (`ScoreDotPlot` with error bars, or a table view), the
  reliability diagrams as small multiples (one small chart per model, so no five-colour
  palette is needed) in a `ChartCard` with a table view, and a table of the McNemar
  results.
- Thesis §11: intervals, McNemar results, calibration and confident errors, title
  overlaps.
- Small fixes from the second audit (16 December 2026):
  - Compare page, "Why can models disagree?": it says all models see the same TF-IDF
    features, which is wrong for DistilBERT. Fix it, and add the confidence explanation
    the Home page already has.
  - Thesis §11: the Random Forest file is 28.4 MB since `e53dc63`; the table still says
    53.0 MB and the text "20–50 times larger" (it is now 11–27 times).
  - `bias_report.py`: fit the probe vectorizers inside each cross-validation fold (a
    `Pipeline` in `cross_val_score`), re-run it (rule 5: keep the old file in
    `ml_models/bias_report_v1/`), and sync the numbers in the README and the thesis.
  - Thesis §7: say that "via:" in ordinary prose takes the rest of its sentence, that a
    run of capitalised words before "contributed to this report" is removed even in
    prose, and that the words Reuters, Breitbart and copyright are removed wherever they
    appear. All are rare; changing the patterns would mean retraining all five models.

---

## Phase 2. Claim-checking backend (highest priority)

Done on 16 December 2026 (branch `feature/claims-backend`, stacked on `feature/statistics`;
decided while you were away, so the points marked *to confirm* need your OK). Choices that
affect numbers:

- **Sentences:** NLTK Punkt (`punkt_tab`), not spaCy: it is already a dependency and gives
  character offsets. Reported speech ("X said that Y", "Y, X said", "Y, according to X"):
  only Y is checked, because the attribution cannot be checked on Wikipedia; Y needs at
  least 4 words. Claims are ranked by the number of signal kinds (name, number, date), then
  by position.
- **Retrieval:** one `generator=search` request returns the introductions of the top 3
  pages, and the best page is read in full up to "See also"/"References"; passages of 3
  sentences, at most 40 per page by keyword overlap, the top 5 by MiniLM cosine similarity.
  Wikimedia now limits clients without contact details in the `User-Agent` to 10 requests
  a minute (200 with them); the first live runs failed with HTTP 429. Requests are paced
  (6.5 s apart, 0.35 s with contact details) and retried once after `Retry-After`.
- **`T_RELEVANCE` = 0.5** from 12 hand-checked claims (a scratch probe, not a test set):
  decisive passages had similarity ≥ 0.59, an unrelated page 0.41–0.48. Passages from the
  right page about something else (0.61–0.74) pass the gate; in the probe they caused 4
  conflicts (3 true claims with a spurious contradiction, 1 false claim with a spurious
  support), each NOT_ENOUGH_EVIDENCE, and no wrong verdict. `T_SUPPORT` 0.5 and
  `T_CONTRADICT` 0.7 as planned.
- **Fact-check ratings:** documented in `docs/API.md`; a TRUE rating needs P(reviewed claim
  entails ours) ≥ 0.5, a FALSE rating P(our claim entails the reviewed one) ≥ 0.5.
- **Downloads** (*to confirm*; licences checked): DeBERTa-v3-base-mnli-fever-anli (MIT,
  378 MB), all-MiniLM-L6-v2 (Apache 2.0, 91 MB) and, for the timing comparison only,
  nli-deberta-v3-xsmall (Apache 2.0, 292 MB). The served NLI model was trained on FEVER-NLI,
  which is built from FEVER claims: Phase 4 must check which FEVER splits it saw.
- **Time per article** (3 articles, 8 claims each, `ml_models/claim_timing.json`): the first
  check at 10 requests a minute took 97 s on average (max 104 s); with cached evidence
  DeBERTa-v3-base took 1.4 s on the GTX 1660 and 7.3 s on the CPU, xsmall 0.9 s and 4.7 s.
  Verdicts over the 24 claims: base 1 SUPPORTED, 1 CONTRADICTED, 22 NOT_ENOUGH_EVIDENCE;
  xsmall 0, 3, 21. Base stays the served model (FEVER in its training data).
- **Time limit** 90 s per article: at 10 requests a minute an uncached article with 8 claims
  can exceed it, and the last claims come back as not checked. Contact details in
  `CLAIM_CHECK_USER_AGENT` avoid that (*to confirm*: whose contact details).
- **Known failure** found while capturing `docs/API.md`: "The Eiffel Tower in Paris was
  completed in 1889 for the World's Fair" came out CONTRADICTED (P = 0.94, from a passage
  about the tower's planned dismantling; the xsmall model agrees). A compound claim whose
  parts are in different passages cannot be supported by any single passage, but one
  passage can contradict it. Candidates for Phase 4, to compare on the tuning split and
  not adopted now: the top passages of a page joined into one premise, split compound
  claims, a stricter `T_CONTRADICT`.
- **API** (*to confirm*, rule 6): `/health` has a new `claim_check` key; new endpoints
  `POST /verify-claims` (503 unavailable, 504 no source reachable), `GET /claim-checks`,
  `GET`/`DELETE /claim-checks/{id}`; table `claim_checks` (migration `0003`), without a
  link to predictions (nothing uses one yet).
- **Tests:** 95 new backend tests (5 need the downloaded models); 249 in all, 248 passed and
  1 skipped locally (the one that needs DistilBERT missing); CI runs 240.

### Package layout

`backend/app/services/claims/`:

| File | Job |
|---|---|
| `extract.py` | Split the article into sentences and pick check-worthy claims |
| `retrieve.py` | Find evidence: Wikipedia, and optionally Google Fact Check Tools |
| `nli.py` | Load the NLI model once; score (claim, evidence) pairs |
| `verify.py` | Combine everything into per-claim verdicts and an article summary |
| `cache.py` | Disk cache for retrieval results (also makes an offline demo possible) |
| `config.py` (or in `app/config.py`) | Thresholds, limits, timeouts, model names, from env/defaults |

Plus `backend/app/routes/claims.py`, `backend/app/schemas/claims.py`, and a small
`claims/__init__.py` that records whether the checker loaded and why not, like
`model_manager` does for the classifiers. Dependencies proposed in Phase 0 (confirm them
in the Phase 2 plan): `httpx==0.29.0` in the runtime `requirements.txt` (small, and the
tests already use it); no new requirements file, because torch and transformers are
already in `requirements-dl.txt` (add a comment there); `sentencepiece` only if loading
the tokenizer fails without it (the model repositories ship a ready `tokenizer.json`).

### 2.1 Claim extraction (`extract.py`)

- Sentence split with NLTK (already a dependency) or spaCy `en_core_web_sm` if it is
  clearly better; justify the choice and keep the dependency optional. NLTK needs its
  `punkt_tab` data, which is not installed locally and not downloaded in CI: add it to
  the `nltk.downloader` line in `.github/workflows/ci.yml`. Docker does not need it (no
  claim module there).
- Work on the **original text** and keep character offsets into it: the UI highlights the
  text the user pasted. Use the boilerplate patterns only to skip sentences that are
  boilerplate; do not pass claims through `strip_boilerplate`, which still deletes words
  in prose ("told Reuters" becomes "told"; "via: a leaked spreadsheet" disappears).
- A sentence is check-worthy if it contains a named entity or capitalised name, a number,
  a date or a measurable fact, and is not a question, quote-only, opinion ("I think",
  "should"), or shorter than ~6 words.
- Skip sentences that start with an unresolved pronoun ("He said…", "This was…"): they
  cannot be checked out of context. Decide how reported speech ("X said that Y") is
  handled (check Y, or the whole sentence) and document the choice.
- Return up to `MAX_CLAIMS` (default 8), keeping their order and character offsets
  (for highlighting in the UI).
- Rule-based and fully unit-tested: it must be explainable in the thesis.

### 2.2 Evidence retrieval (`retrieve.py`)

- **Query building:** turn a claim into a search query (entities + key nouns), not the raw
  sentence.
- **Wikipedia:** MediaWiki API (`action=query&list=search`, then plain-text extracts).
  Take the top 3 pages, split into passages of a few sentences, rank passages against the
  claim with a small sentence-embedding model (e.g. `sentence-transformers/all-MiniLM-L6-v2`,
  Apache 2.0, 87 MB; or mean-pooled embeddings via `transformers` to avoid an extra package), keep
  the top `TOP_PASSAGES` (default 5) together with their similarity scores (the relevance
  gate in 2.4 needs them). The extracts API returns a whole page for only one page per
  request, and pages such as "Donald Trump" are very long: cap the passages per page, or
  keep only passages that share a keyword with the claim before ranking them.
- **Google Fact Check Tools API (optional):** `claims:search` with the key from env var
  `FACTCHECK_API_KEY`. If the key is missing, skip it and say so in the response. Show the
  publisher's own rating text ("False", "Mostly false", ...) as is; map it to a stance only
  for unambiguous ratings, and document the mapping.
- Use `httpx`, so the tests can replace the network with `httpx.MockTransport`. Timeouts
  on every call (`RETRIEVAL_TIMEOUT_S`), a polite rate limit, a `User-Agent`, and a disk
  cache keyed by query (`backend/data/cache/`, git-ignored and docker-ignored). A failing
  source must never fail the whole request: return what is available plus a `warnings`
  list.

### 2.3 NLI (`nli.py`)

- A pretrained NLI model from Hugging Face trained on MNLI/FEVER/ANLI, e.g.
  `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT; 352 MB, because its weights are
  stored in half precision: load them as float32, since the GTX 1660 and the CPU are
  slow in half precision; ask before downloading, rule 6). Read the label order from the
  config, never assume it: this model uses 0 = entailment, 1 = neutral,
  2 = contradiction; the `cross-encoder/nli-deberta-v3-*` models use 0 = contradiction,
  1 = entailment, 2 = neutral. Write down which FEVER-derived data it was trained on;
  Phase 4 needs it. Consider a smaller variant if CPU latency is too high, e.g.
  `cross-encoder/nli-deberta-v3-xsmall` (Apache 2.0, 270 MB, trained on SNLI and MNLI
  only, so it has never seen FEVER); measure both on CPU and on the GTX 1660 and report.
- Download the models once with a script pinned to a model revision, into
  `ml_models/nli/` and `ml_models/embedder/` (git-ignored and docker-ignored, like
  `ml_models/distilbert/`). The API never downloads anything at startup.
- Loaded once in the FastAPI lifespan, like `model_manager` does; imports of torch and
  transformers only inside the load function. Load failure → module unavailable, API
  still starts, `/health` lists the reason.
- Batch the (claim, passage) pairs; use the GPU if available.

### 2.4 Decision rule (`verify.py`)

For each claim, over all its evidence passages:

- Only passages with retrieval similarity ≥ `T_RELEVANCE` may decide a verdict. NLI models
  often call a passage on the same topic, but about a different year or figure, a
  contradiction.
- `SUPPORTED` if max P(entailment) ≥ `T_SUPPORT`
- `CONTRADICTED` if max P(contradiction) ≥ `T_CONTRADICT`, by default stricter than
  `T_SUPPORT`, because a wrong "contradicted" is the more harmful mistake
- if both fire on different passages: `NOT_ENOUGH_EVIDENCE` with `conflict: true`, and
  both passages are returned and shown
- otherwise `NOT_ENOUGH_EVIDENCE`
- a fact-check match with an unambiguous rating can decide the claim; it is shown as the
  evidence with its link

Defaults for now: `T_SUPPORT` 0.5, `T_CONTRADICT` 0.7, `T_RELEVANCE` set from a few
hand-checked examples and written down. All three are tuned in Phase 4 on a labelled
tuning split, never on the test split. Keep `TOP_PASSAGES` the same for tuning and use:
the maximum over more passages gives more chances for a false verdict.

Per claim return: claim text, offsets, verdict, conflict flag, scores, best evidence
snippet, source title and URL, source type (wikipedia/factcheck). Per article: counts per
verdict, number of claims found, processing time, warnings, module/model versions.
**No overall FAKE/REAL and no combined score.**

### 2.5 API

- `POST /verify-claims` with the same text validation as `/predict` (reuse
  `ArticleText`). A **separate endpoint**, not part of `/predict`, so predictions stay
  fast; the frontend calls it only when the user asks (rule 11).
- Report the module in `/health` under its own key, e.g.
  `claim_check: {available, reason, nli_model}`, never in `models_loaded` or
  `model_errors` (rule 7). This changes an existing endpoint's response, so it goes into
  the phase plan for my OK (rule 6).
- 503 with a clear message if the module is unavailable; 504-style message or partial
  result if retrieval times out.
- Add the router in `main.py`. Update `docs/API.md` with real captured responses.

### 2.6 Storage (optional but recommended)

- New table `claim_checks` via a new Alembic revision `0003_...`: id, created_at,
  article (or a hash and a preview), results JSON (SQLAlchemy `JSON`, portable to SQLite),
  counts per verdict, processing_ms, nli_model. Portable SQL only (tests use SQLite).
- Optional `prediction_id`/`comparison_id` link if the check was run together with a
  prediction. Do not change the `predictions` table.

### 2.7 Tests

- Unit tests for extraction on fixed texts: claims kept; opinions, questions and
  pronoun-led sentences dropped; offsets correct in the original text; a claim containing
  "told Reuters" keeps the word.
- Retrieval with mocked HTTP (no network): Wikipedia success, empty result, timeout,
  missing Fact Check key.
- Verification with a **fake NLI scorer** injected (no torch in CI): threshold logic, the
  relevance gate, a conflict giving NOT_ENOUGH_EVIDENCE with the flag set,
  NOT_ENOUGH_EVIDENCE when nothing is retrieved.
- API tests: module available (with fakes) and unavailable (503), validation errors,
  `/health` still satisfies the CI smoke-test check, the migration test still passes.
- The shared test client starts the full app, so on a machine with the NLI model every
  local test run would load it: add a setting (e.g. `CLAIM_CHECK_ENABLED`) that
  `tests/conftest.py` switches off; the API tests inject fakes.
- A test marked to run only when torch and the NLI model are present (like
  `DISTILBERT_AVAILABLE`): "X is safe" vs "X is not safe" with the same evidence passage
  gives opposite stances.
- Report the average and maximum time per article on CPU and GPU for 3 example articles.

---

## Phase 3. Claim-checking frontend

Done on 16 December 2026 (branch `feature/claims-frontend`, stacked on
`feature/claims-backend`; decided while you were away, so the points marked *to confirm*
need your OK). Choices:

- **Score label:** `fake_probability` is labelled "P(unreliable-source style)" on Home (panel
  "Writing style"), Compare (one column with the 50% line; the old "Confidence" column, the
  same number seen from the other side, is gone), Explainability, History (table and detail
  view) and the Dashboard's recent list; for saved rows it is derived from the verdict and
  `confidence` (`styleProbability`). The Dashboard tile and the Analytics tile, per-model
  column and bands keep the stored `confidence`, now called "confidence in the verdict":
  they are aggregates computed by `/analytics` (`avg_confidence`, `confidence_bands`), and
  showing averages of P(FAKE) instead would need new API fields (rule 6). *To confirm.*
- **Colours:** SUPPORTED aqua `#00b894` (dark `#00a888`), CONTRADICTED violet `#6a4ce2`
  (`#9887ef`), NOT_ENOUGH_EVIDENCE grey `#666666` (`#9c9c9c`). Validator: aqua and violet
  pass in both modes (colour-blind ΔE 27.0 light / 15.1 dark, normal vision 33.7 / 23.7).
  Aqua's contrast on the light surface is 2.54 (WARN), so a verdict is never colour alone:
  badges carry an icon and text, and the claims in the article are underlined solid, wavy
  or dotted. Violet is close to the REAL blue (ΔE 12.4 / 10.9 for normal vision, 4.9 / 1.4
  for colour-blind vision, below the floors for series in one chart); they never share a
  chart and both always come with text. Magenta, the alternative, failed next to aqua for
  deuteranopia (ΔE 4.4 / 0.4) and is close to the FAKE orange (14.0 / 14.4).
- **Saved checks** are listed on the Claim check page (the newest 10, with Open and Delete),
  not in History: History, its filters and the analytics are built around predictions.
- **Progress:** `/verify-claims` answers in one response, so there is no per-step status;
  the UI shows the elapsed seconds, skeletons and why a first check can take over a minute.
- **Text sent:** `text.trim()`, because the API strips the text before computing offsets;
  offsets are code points (`Array.from`). On Home the check runs on the analyzed text and is
  cleared by the next prediction; the marked article is shown on the Claim check page only
  (on Home the article is in the text box above).
- **About:** new "Claim check" section; the System section said comparisons are not stored,
  which was wrong (one row per model), and now says where predictions and claim checks are
  stored.
- **Left for Phase 8** (existing, not changed): Compare's agreement banner uses
  green/amber/red, and History's Delete links and "Clear history" button are red.
- **Tests:** 26 new frontend tests, 100 in all; lint, tests and build pass. Checked in Edge
  against the real API with the NLI model (light and dark, 1440 and 390 px wide): no console
  errors or horizontal overflow; "Open" on a saved check moves focus and the view to the
  result, below the sticky header on phones.

The phase as planned:

- **Home page:** after a prediction, a **"Check claims"** button calls `/verify-claims`
  and shows a second panel, "Claim check", next to the existing result. It does not run
  automatically: it takes 10–30 s and sends the text to outside services (rule 11). The
  existing panel is renamed to make clear it is a style signal, e.g. "Writing style".
  **The label must describe the number shown:** "P(unreliable-source style)" fits
  `fake_probability`, not the current "Confidence" value, which is the probability of the
  predicted class. Use the same wording on every page that shows the score (Compare,
  History, Analytics, Dashboard), or explain in the phase plan why not. Those pages store
  only `confidence`, but P(FAKE) follows from the stored verdict (P(FAKE) = confidence
  for FAKE, 1 − confidence for REAL), so no migration is needed. Keep the existing
  not-a-fact-check notice.
- **New page `/claims` ("Claim check")** in the sidebar: paste an article, see each
  extracted claim with its verdict, the evidence snippet, the source link and the scores;
  the claim sentences highlighted in the article (`HighlightedText` marks words, not
  character ranges, so this needs a new offset-based component).
- **Verdict styling:** three states with an icon + text label, never colour only. Do not
  use red/green, and do not reuse the REAL/FAKE blue and orange either: that would tie the
  claim verdicts to the style verdicts. Add new tokens to both `index.css` and
  `theme/tokens.js`, checked with the dataviz palette validator in light and dark mode.
  `Verdict` knows only REAL/FAKE: add a separate claim-verdict badge.
- Loading state (it can take 10–30 s): skeletons and a per-step status if feasible;
  unavailable state when `/health` says the module is off (`useModelStatus` reads only
  `models_loaded` and `model_errors`: extend it or add a hook); partial-result warnings.
- Next to the button: which services receive the sentences (Wikipedia; Google Fact Check
  if enabled).
- Text under the panel: "Claims are checked against Wikipedia and published fact-checks.
  Recent or local news often has no evidence yet, so 'not enough evidence' is common and
  does not mean the claim is false."
- Optional: show claim checks in History (separate filter or tab) if 2.6 was done.
- Tests in the existing style (`vi.mock` of `src/api.js`, `renderWithProviders`, fixtures
  in `src/test/fixtures.js`, `beforeEach(() => { ... })` with braces). Follow the ESLint
  React Compiler rules from `CLAUDE.md`. Lint, tests and build must pass.

---

## Phase 4. Claim-checking evaluation

Partly done on 16 December 2026 (branch `feature/claims-eval`, stacked on
`feature/claims-frontend`; decided while you were away, so the points marked *to confirm*
need your OK). `python -m train.eval_claims --part sanity|robustness|news|review` writes one
section each of `ml_models/claim_check_eval.json`. Wikipedia answers are cached in
`data/cache/eval/` (git-ignored), so reruns send no requests. All runs use the served
settings (thresholds 0.5 / 0.7 / 0.5, 8 claims, 5 passages, no fact-check key, no contact
details in the `User-Agent`); nothing was tuned on these sets.

- **FEVER (steps 1 and 5): not run, waiting for you.** Contamination: the NLI model was
  trained on MNLI, ANLI and NLI-FEVER train (763,913 pairs); NLI-FEVER's train part is built
  from FEVER's train claims, and its dev and test parts are FEVER's shared-task `paper_dev`
  and `paper_test`, so those two are not training data (the dataset card notes 3 claims
  shared between dev and train). The model card reports 0.777 accuracy on NLI-FEVER dev:
  FEVER is in-domain, so its results are a best case. Licence CC BY-SA 3.0. Gold evidence is
  given as page and sentence ids in the 2017 dump (over 1 GB, rule 6);
  `copenlu/fever_gold_evidence` has the sentence text for SUPPORTS/REFUTES claims (its NOT
  ENOUGH INFO evidence is retrieved, not gold; licence metadata cc-by-sa-3.0 and gpl-3.0).
  *Choose:* (a) the claims only, end-to-end with live Wikipedia; (b) also the copenlu gold
  evidence for the oracle step; (c) also the dump. Tuning the thresholds on `paper_dev` is
  Phase 7 (ask first).
- **Sanity set** (40 author-written claims, synthetic): 27 correct, 0 wrong, 13
  NOT_ENOUGH_EVIDENCE (9 of them conflicts: one passage supports, another contradicts).
  65 Wikipedia requests. Typical misses: a passage about a later event contradicts the claim
  (S13, the French Revolution began in 1789: the flight to Varennes in 1791, P = 0.993); a
  loosely related sentence supports a false claim and a conflict saves it (S02, Sydney as
  capital: "Australia's financial capital", P = 0.838); retrieval finds the wrong page
  (S25, "Au" → Astronomical unit), a heading as a passage (S21), a query without the decisive
  words (S12), similarity just under the gate (S35, 0.451). The extractor itself would skip
  S29, S39 and S40 (too short); the evaluation checks each claim directly.
- **Robustness articles:** the 12 Northbridge articles give 42 claims, 41
  NOT_ENOUGH_EVIDENCE and 1 CONTRADICTED (C3: "David Ruiz" matches an unrelated David Ruiz
  on Wikipedia, P = 0.912). B1, the absurd claim, is not SUPPORTED. The style scores match
  `robustness.json`. Three new wire-style pairs with a true and a false version (R1 Amazon,
  R2 Berlin Wall, R3 capital of New Zealand): R1 as expected (SUPPORTED / CONTRADICTED); R2
  true version NOT_ENOUGH_EVIDENCE (conflict), false version CONTRADICTED; R3 true version
  SUPPORTED, false version (Auckland) NOT_ENOUGH_EVIDENCE (conflict: "Between 1842 and 1865
  Auckland was the capital" contradicts at 0.996, but another passage supports). The style
  models say REAL for both versions of every pair, and their P(FAKE) moves by at most 0.02.
  So the claim check gives the true and the false version different verdicts in all three
  pairs (fully as expected only in R1), while the style models cannot tell them apart.
- **News articles** (25 FAKE- and 25 REAL-labelled from each test split, seed 42, live
  Wikipedia): 599 claims from 100 articles (6.0 per article; 50 articles had more
  check-worthy sentences than the 8 checked; 2 had none). 22 SUPPORTED (3.7%), 35
  CONTRADICTED (5.8%), 542 NOT_ENOUGH_EVIDENCE (90.5%, 3 of them conflicts); 41 articles
  have at least one decided claim. The verdicts do not follow the publisher labels: claims
  from REAL-labelled articles were CONTRADICTED more often (7.0% against 4.3%) and SUPPORTED
  less often (2.9% against 4.7%). Time: 10.9 requests and 77 s per article on average
  without a cache (median 89 s, max 131 s); 47 of the 100 articles would exceed the served
  90 s limit, so the last claims would come back unchecked. With the evidence cached and the
  90 s limit applied, an article takes 1.8 s on average and every verdict is the same. 11 articles had warnings, none failed.
- **Review sheet:** `ml_models/claim_check_review.csv` holds 50 of the 57 decided verdicts
  (22 SUPPORTED, 28 CONTRADICTED) with the claim, the evidence passage and its link.
  Semicolon-separated UTF-8, so Excel opens it as columns. *Please mark* each row in `mark`
  as `correct`, `wrong` or `irrelevant` (the evidence is about something else), and put
  `yes` in `time_mismatch` when a wrong CONTRADICTED comes from the article's age; then
  `python -m train.eval_claims --part review` adds the shares to the JSON. A first reading
  (not marks): many decided verdicts rest on passages about another time or event (R24, "No
  charges have been brought against Netanyahu" in 2017, contradicted by the 2019
  indictment; R35, a Yemen famine figure contradicted by a passage on Gaza in 2024), and
  some claims are not sentences: Punkt splits after "Gov." (R04, R09: "...and New Jersey
  Gov."), and a heading (R11) and a site footer (R40) passed the extractor.
- **Step 6 (results on the Models or About page): not done.** It needs a new `/models` key
  (rule 6), and the numbers are not final before the review marks and FEVER. *To confirm.*
- **For Phase 7:** the conflict rule causes most NOT_ENOUGH_EVIDENCE on clear cases (9 of 40
  sanity claims; 2 of the 6 versions of the real-fact pairs). Candidates, to compare on
  FEVER `paper_dev` only: majority or best-passage decisions instead of "any contradiction
  blocks", a stricter `T_CONTRADICT`, preferring passages from the page that matches the
  claim's subject. **For Phase 8:** add "Gov." and similar titles to Punkt's abbreviations
  (then rerun the news part, about 2 hours).
- The thesis chapter on the claim check (method and these results) is left for Phase 9.

Script `backend/train/eval_claims.py` → `ml_models/claim_check_eval.json`.

1. **FEVER** (check the licence; ask before downloading).
   - **Contamination check first:** the suggested NLI model lists FEVER among its
     training data (2.3). Confirm that the evaluation splits were not part of it. Even
     then, FEVER is in-domain for this model and unlike news (short claims edited from
     Wikipedia sentences), so report the FEVER results as a best case, not as performance
     on news. Scoring the xsmall cross-encoder (2.3), which never saw FEVER, on the same
     claims shows how much that helps.
   - Use the labelled shared-task splits: tune `T_SUPPORT`, `T_CONTRADICT` and
     `T_RELEVANCE` on one labelled split (e.g. a sample of `paper_dev`) and report on
     another (e.g. `paper_test`), never the same. Sample sizes around 1,000 claims per
     split, stratified by label, fixed seed.
   - **(a) Oracle evidence:** give the NLI model FEVER's gold evidence sentences. This
     measures the NLI step alone. FEVER gives the evidence as page and sentence numbers in
     its 2017 Wikipedia dump, which is well over 1 GB: ask before downloading it, or use a
     preprocessed copy that includes the sentence text (check its licence, and that it is
     not the NLI model's training data). NOT ENOUGH INFO claims have no gold evidence:
     document how they are handled (e.g. retrieved evidence, or excluded with a note).
   - **(b) End-to-end:** the real pipeline with live Wikipedia retrieval. Note that FEVER
     was built on a 2017 Wikipedia dump, so live pages differ; report this as a limitation.
   - Report accuracy, macro-F1, per-class precision/recall/F1, confusion matrix,
     retrieval hit rate where measurable, time per claim.
2. **News articles from the app's own test sets.** This is the check of how the module
   behaves on its real input.
   - Run the checker on 100 test articles (50 ISOT, 50 WELFake, fixed seed): claims found
     per article, the share of each verdict, time per article.
   - Claude prepares a CSV of 50 decided verdicts (SUPPORTED/CONTRADICTED) with the claim,
     the evidence and its link; I mark each as correct, wrong, or evidence irrelevant. The
     script reads the marked CSV and reports the share correct.
   - The articles are from 2016–17 and Wikipedia describes today ("X is the current
     minister" was true then): count how many wrong CONTRADICTED verdicts come from this
     time mismatch.
3. **Robustness cases:**
   - Every Northbridge case also gets a claim-check result, saved next to the style
     scores (extend `train/robustness.py` or a sibling script; rule 5). Northbridge is
     fictional, so NOT_ENOUGH_EVIDENCE is expected. B1 (absurd claim) not being SUPPORTED
     is a sanity check, not evidence: nothing can be retrieved for it.
   - Add 2–3 wire-style articles that state well-documented falsehoods about real facts
     that do not change over time (geography, historical dates), plus their true
     versions. Expected: the style models say REAL for both; the claim check should say
     CONTRADICTED for the false versions and SUPPORTED for the true ones. This is the
     central demonstration that the second signal adds information; report it whatever
     the result.
4. **Sanity set:** a small author-written set (~40 claims) about well-known facts:
   true statements, false statements, and negated pairs (e.g. capital cities, dates,
   scientific facts). Label it clearly as synthetic and author-written in the file and
   in the thesis.
5. **Error analysis:** take 30 FEVER errors and classify them: claim extraction,
   retrieval missed, wrong passage ranked first, NLI wrong, threshold. Save the counts
   and 5 short examples.
6. Show the results on the Models or About page (a "Claim check" section with the
   numbers coming from the JSON, like the existing metrics).

---

## Phase 5. BiLSTM (completes the concept document's comparison)

Done on 16 December 2026 (branch `feature/bilstm`, stacked on `feature/claims-eval`; decided
while you were away, so the points marked *to confirm* need your OK).

- **Concept document:** it is not in the repository, so its paragraph could not be quoted.
  Built: one BiLSTM for the "deep learning (LSTM/GRU/CNN)" family. *Please paste the
  paragraph* so the model can be checked against it.
- **Model** (`services/lstm_model.py`, `train/train_lstm.py`; thesis §9 has the table):
  `prepare_transformer_text`, lowercased words, numbers as `<num>`, punctuation dropped, the
  first 300 tokens; vocabulary of the 50,000 most frequent words seen at least twice in the
  fitting part; trainable 128-d embeddings, one BiLSTM layer (128 per direction, packed
  sequences), max + mean pooling, dropout 0.3; Adam 1e-3, batch 64, clipping 1.0, seed 42;
  early stopping (patience 1, at most 6 epochs) and temperature on the same held-out 10% of
  the training split. Nothing tuned; no GloVe (an 800 MB download).
- **Results** (setup B, served): combined accuracy 0.923, F1 0.913, ROC-AUC 0.979, Brier
  0.055; F1 0.940 on ISOT and 0.874 on WELFake. Stopped after epoch 4, kept epoch 3;
  *T* = 1.22. Training took 3.7 min on the GTX 1660 (all three setups about 22 min, 7 of
  them training; the claim-check evaluation used the GPU at the same time). Inference in
  batches: 0.54 ms per article on the GPU, 1.9 ms on the CPU (6 threads). One article at a
  time on an idle machine (20 ISOT articles): 17 ms on the GPU and 26 ms on the CPU, the
  explanation another 45 / 133 ms. DistilBERT, re-measured on the same articles: 15 / 59 ms
  and 25 / 118 ms; the docs had 13 / 54 and 33 / 132 from another sample and now show the
  new pair. Cross-dataset: A 0.980 / 0.561, C 0.644 / 0.890 (ISOT / WELFake accuracy).
  Robustness: style spread 0.40, wording 0.30, negation 0.005; no Northbridge article above
  0.5.
- **What it shows:** the BiLSTM does not beat logistic regression (combined difference 0.43
  points, McNemar p = 0.26 after Holm) and is behind the SVM, so word order without
  pretraining adds nothing measurable here; DistilBERT's lead looks like the effect of pretraining.
- **Statistics rerun** (`significance.json`, `robustness.json`; the earlier files are in
  `ml_models/before_bilstm/`): the existing models' intervals, calibration and subset scores
  are unchanged, but Holm now corrects 45 tests instead of 30. One earlier decision changed:
  Naive Bayes vs Random Forest on ISOT (0.61 points) was significant (p = 0.021) and no
  longer is (p = 0.125). 39 of the 45 tests are significant.
- **Wiring:** `model_manager.OPTIONAL_MODELS` + `load_optional_model`, `predictor._is_neural`,
  the `ModelName` Literal gains `bilstm`, and `/health`, `/models` and `/compare` include it
  when it is loaded. No response shape changes, but `model` accepts a new value and
  `/models` has a new key. *To confirm (rule 6).* Frontend: `MODEL_LABELS`, `NEURAL_MODELS`
  (not installed, no global terms, per-model gradient note); cross-dataset tables sorted in
  the canonical model order. CI smoke check allows `bilstm` in `model_errors`.
- **Weights:** `ml_models/bilstm/` (27 MB) is git- and docker-ignored like DistilBERT's.
  It could be committed (below GitHub's 50 MB warning). *To confirm.*
- **Clean-up:** deleted the empty `lstm_model.h5` and `train_bert.py`. DistilBERT's script
  now shares `train/neural.py` with the BiLSTM; a `--limit 2000` trial on the GPU after the
  change trained, calibrated (*T* = 1.81) and evaluated, and saved nothing. (A CPU trial with
  the GPU hidden through `CUDA_VISIBLE_DEVICES` failed before training inside transformers,
  which still asked the hidden GPU for its properties; unrelated to the change.)
- **Found in review:** the first `explain()` switched the whole network to training mode for
  the cuDNN backward pass, so a prediction running at the same moment could apply dropout.
  Now only the LSTM layer is switched (one layer, no dropout of its own), under a lock.
- **Fixes along the way:** Compare and About said DistilBERT reads capital letters; it is
  `distilbert-base-uncased` and lowercases its input.
- **Tests:** backend 269 (new `test_lstm.py`; CI runs 254 of 268), frontend 102.

The concept document promises traditional ML vs deep learning (LSTM/GRU/CNN) vs
transformers. Only the first and last exist. The concept document is not in the
repository: quote its relevant paragraph in the phase plan, so the model matches what was
promised. Time-box this phase to about two days of work.

- Implement in **PyTorch** (already in `requirements-dl.txt`), not Keras. Delete the
  empty legacy `lstm_model.h5` and `train_bert.py` once the new model exists.
- `train/train_lstm.py` following the model-module convention in `CLAUDE.md`
  (MODEL_KEY, MODEL_FILE, DISPLAY_NAME, ..., entries in `train_all.py` or a separate
  optional entry like DistilBERT, `cross_dataset.py`, `model_manager`, the `ModelName`
  Literal and frontend `MODEL_LABELS`).
- Input: the same split as the other models. Tokenisation from
  `prepare_transformer_text` (lowercased; keep stopwords and word order).
  Embeddings: start with trainable embeddings; pretrained GloVe 100d only if time allows
  (`glove.6B` is about an 800 MB download: ask first). Bidirectional LSTM, max length
  256–400 tokens, dropout, early stopping on a validation split carved from the training
  split.
- Temperature scaling for calibrated probabilities, as for DistilBERT.
- Optional serving behind the same `predict_proba` interface (`input_kind` like the
  transformer), gradient × input explanations, unavailable without torch. It will be
  missing in CI and Docker: add it to the `model_errors` allowed by the CI smoke test
  (rule 7).
- Run setups A/B/C of the cross-dataset experiment and add it to `robustness.py`.
- Report training time on the GTX 1660 and inference time on CPU.

---

## Phase 6. Fact-checker-labelled test sets for the style models (optional)

Partly done on 16 December 2026: LIAR only (branch `feature/truth-eval`, stacked on
`feature/cleanup`; decided while you were away, so the points marked *to confirm* need your
OK).

- **Licence:** LIAR's README says "You are allowed to use this dataset for research purposes
  only" and "The original sources retain the copyright of the data". A thesis is research
  use, so `python -m data.download_liar` fetches the zip from the author's page (SHA-256
  pinned) into the git-ignored `data/external/liar/`. Nothing of it is committed, and the
  results files store statement ids, not texts.
- **Data:** the three files together as one test set (nothing is trained on LIAR), 12,836
  statements. Dropped: 18 whose cleaned text has two ratings, 27 repeats, and 35 found word
  for word inside an article of the ISOT or WELFake training split (at least 6 cleaned
  words; the 8 looked at are quotations, such as a Trump tweet about the New York Times;
  none is identical to an article). 12,756 remain. Mapping as planned: FAKE =
  pants-fire/false/barely-true, REAL = mostly-true/true, half-true left out (10,133
  statements: 5,627 FAKE, 4,506 REAL). The plan did not say which side half-true takes in
  the second mapping; it counts as REAL there, the common 3/3 split. *To confirm.*
- **Results** (`python -m train.truth_eval` → `ml_models/truth_eval.json`, ~15 min, all six
  models): no model beats answering FAKE every time. Accuracy is 0.546–0.556 and every 95%
  interval contains that answer's 0.555; F1 is 0.639–0.710, below its 0.714. ROC-AUC is
  0.519–0.561, every interval above 0.5, so there is a weak signal: mean P(FAKE) is highest
  for pants-fire in every model (DistilBERT 0.60 for true, 0.74 for pants-fire). The models
  call 67–98% of the statements FAKE (44.5% are REAL), and every Brier score (0.254–0.377)
  is worse than giving everything the base rate (0.247). With half-true as REAL, accuracy is
  0.44–0.51 against 0.559 for always REAL. As expected, near chance, and reported as that in
  the thesis (§6, §10, §11, the findings in §1, §16, §18).
- **Claim check on LIAR** (`python -m train.eval_claims --part liar`, section `liar` of
  `claim_check_eval.json`, ~15 min, 117 requests): 50 statements from each side of the main
  mapping (seed 42). PolitiFact's "Says ..." prefix is removed first (24 of the 100), so the
  claim itself is checked. *To confirm.* 34 statements had no check-worthy sentence, and 2
  failed because Wikipedia sent an unreadable answer (the same request worked when sent
  again later, so it was transient; the client retries only HTTP 429 and 503). The other 64
  gave 67 claims. 36 statements led to a relevant passage, and 8 got a verdict: the 4
  SUPPORTED are rated true or mostly true, the 4 CONTRADICTED barely true, false or
  pants-fire, and 1 more is a conflict. Too few verdicts for a rate, but none goes against
  the rating.
- **Not done:**
  - **FakeNewsNet** (PolitiFact part): skipped. Its repository ships URLs, so it needs
    crawling news sites (ask first, as planned), and many links are dead. *To confirm*
    whether you want it.
  - **Models page:** `truth_eval.json` is not served. Showing it needs a new `/models` key
    (rule 6), the same decision as Phase 4's claim-check results. *To confirm:* add
    `truth_eval` (and the claim-check results) to `/models` and show them on the Models
    page?
- **Tests:** backend 286 (new `test_truth_eval.py` with 14 tests on small hand-made LIAR
  files, 2 more in `test_eval_claims.py`; CI runs 271 of 285), frontend 106 unchanged.

The phase as planned:

Goal: one table showing how the style models do on labels that come from fact-checkers
instead of publishers.

- **LIAR** (12.8K PolitiFact statements, 6 labels). Check the licence. Map to binary
  and document it, e.g. FAKE = pants-fire/false/barely-true, REAL = mostly-true/true,
  half-true excluded (also report the result if half-true is included). Its items are
  one-sentence statements, not articles, so models trained on full articles will
  probably score near chance: report it as that.
- **FakeNewsNet, PolitiFact part only (optional).** Its labels come from PolitiFact
  fact-checks. The repo ships URLs, not texts, and many links are dead: ask before
  crawling, report how many articles could be fetched. Its real articles still come
  mostly from mainstream outlets and its fake ones from fringe sites, so it is not a
  clean truth test either; say so. Do **not** use the GossipCop part: its REAL side is
  one publisher (E! Online), the same confound as ISOT.
- Remove overlaps between LIAR and FakeNewsNet (both come from PolitiFact) and with the
  training data.
- Score all served models (no retraining); report accuracy, F1, ROC-AUC, Brier and the
  share predicted REAL, separately per dataset (LIAR is short statements, not articles).
- Also run the claim checker end-to-end on a sample of LIAR statements and report how
  often it finds evidence at all.
- Script `train/truth_eval.py` → `ml_models/truth_eval.json`; show it on the Models page.

---

## Phase 7. Tuning (optional; ask me first)

Done on 17 December 2026 (branch `feature/tuning`, stacked on `feature/truth-eval`), as
planned that day: one validation split, the lowest Brier score as the criterion, the old
results in `ml_models/before_tuning/` and the old models in git history only. The
claim-check thresholds were not tuned; that waits for the FEVER decision (Phase 4).

- **Search** (`python -m train.tune` → `ml_models/tuning.json`, 31 min, 20 of them loading
  the data; `tests/test_tune.py`): candidates are scored on the 10% of the training split
  that the BiLSTM and DistilBERT hold out (4,975 articles, stratified, seed 42), with the
  TF-IDF vectorizer fitted once on the other 90%. Grids: logistic regression C 0.25–32 (set
  as alpha = 1/C, since scikit-learn 1.10 deprecates C), SVM C 0.03–3, Naive Bayes alpha
  0.01–1, Random Forest 100/200/300 trees × depth unlimited/100/50; a forest whose file
  would exceed 50 MB (estimated from its node count) is not eligible. Chosen: logistic
  regression C = 8 (was 1), SVM C = 1 (unchanged), Random Forest 300 trees (was 200),
  Naive Bayes alpha 0.01 (was 1). Naive Bayes's value is the edge of its grid; the gains
  were shrinking (validation Brier 0.0909 → 0.0901 for the last step). Decided after the
  phase: the grid is not extended (that would mean a new search, retraining and every
  result script again, about 2.5 hours); the thesis states it as a limitation (§16).
- **Retrained** once with `train_all` (22 min). Combined test set, before → after:
  logistic regression accuracy 0.928 → 0.938, Brier 0.057 → 0.047, ECE 0.056 → 0.012;
  Naive Bayes 0.863 → 0.871, Brier 0.101 → 0.094; Random Forest 0.898 → 0.896, Brier
  0.0974 → 0.0975; the SVM identical (its file is smaller only because the old one was
  saved before the switch to lzma). Logistic regression and the SVM no longer differ on the
  combined test set (McNemar, p = 0.46; before, the SVM was ahead, p = 1.1 × 10⁻⁶); on the
  splits they now differ in opposite directions (SVM ahead on ISOT by 0.34 points, p =
  0.041; logistic regression on WELFake by 0.94, p = 0.0007).
- **Outside the training sources the gain does not carry over:** trained on ISOT only
  (setup A), the tuned logistic regression ranks WELFake better (ROC-AUC 0.695 → 0.716)
  but its probabilities there are worse (Brier 0.314 → 0.354), and in the robustness check
  it now follows style as strongly as the SVM (spread 0.65 → 0.88). On LIAR the served
  logistic regression also does worse (ROC-AUC 0.545 → 0.534, Brier 0.295 → 0.341); the
  LIAR conclusions stand (no model beats answering FAKE every time, ROC-AUC 0.52–0.56).
- **Random Forest:** the 300-tree forest won on validation by a small margin (Brier 0.0959
  against 0.0965 for 200 trees) and is not better on the test set, while its file grew
  from 28.4 to 42.6 MB (under the 50 MB limit), loading takes 5.3 s instead of 3.8 s and
  one article 60 ms instead of 38 ms (median of 30, timed directly). Kept, because
  reverting after seeing the test scores would be choosing on the test set. Decided after
  the phase: the 300 trees stay.
- **Reran**, one at a time: `cross_dataset` (24 min), `significance` (18 min),
  `robustness`, `bias_report` (20 min), `truth_eval` (16 min), and the new
  `eval_claims --part style`, which recomputes only the style scores in the claim-check
  evaluation's robustness section and keeps its claim-check results (no network; it also
  added the BiLSTM, which that section predated). The style models still say REAL for both
  versions of every true/false pair (Phase 4), now moving by at most 0.03 (Naive Bayes on
  R1; 0.02 before). Every SVM, BiLSTM and DistilBERT number is unchanged.
- **Docs:** thesis §9 (settings), §10 (new *Hyperparameter search*), §11 (every table, new
  *Effect of the hyperparameter search*), §12 (top terms), §15–§18; README, USER_MANUAL,
  API.md (examples recaptured), CLAUDE.md; "300 trees" on the About, Compare and
  Explainability pages. Found on the way and fixed: §12 said "not" is one of logistic
  regression's strongest REAL terms; since the negation fix it has been a FAKE term (§7
  finds more negation in the fake articles). The earlier phase notes in this file keep the
  numbers from before tuning.
- **Tests:** backend 297 (new `test_tune.py` with 10 tests, one more in
  `test_eval_claims.py`; CI runs 282 of 296), frontend 106 unchanged; lint and build pass.

The phase as planned:

- A validation split carved from the training split only, a small hyperparameter search
  (C for LR/SVM, alpha for NB, trees/depth for RF), retrain the four TF-IDF models once,
  save the old results first (rule 5). DistilBERT is not retrained.
- Re-run `significance.py` (Phase 1) and the other result scripts afterwards, so every
  number matches the served models.

---

## Phase 8. Audit leftovers and clean-up

Done on 16 December 2026 except two items that change existing endpoints (branch
`feature/cleanup`, stacked on `feature/bilstm`; decided while you were away, so the points
marked *to confirm* need your OK).

- **Dead files:** deleted `backend/models/model.pkl` and `vectorizer.pkl` (both empty) and
  `ml_models/tfidf_vectorizer.pkl` (372 KB, loaded by nothing: every model carries its own
  vectorizer in its pipeline), with their `.dockerignore` lines. The LSTM/BERT stubs went in
  Phase 5. `python-multipart` is gone from `requirements.txt`: nothing uses forms or uploads
  (no `Form`, `File` or `UploadFile`), and the backend suite passes with the package blocked.
- **Brier in `cross_dataset.json`:** `_round` dropped it, so only the BiLSTM and DistilBERT
  rows (written by their own scripts) had it. After the rerun every model has it for every
  setup and test set. Every other number is identical to the previous file (compared field
  by field; only `training_seconds` and `generated_at` changed), and setup B's scores match
  `metrics.json`, so the previous file is kept in git history, not a backup folder (rule 5).
  What it adds: out of domain the probabilities are mostly worse than a constant 0.5, whose
  Brier score is 0.25. Trained on ISOT only (setup A) and scored on WELFake, logistic
  regression scores 0.314, the SVM 0.397, Naive Bayes 0.386, the BiLSTM 0.380 and
  DistilBERT 0.348; only the Random Forest stays below (0.238). Trained on WELFake only (C)
  and scored on ISOT: 0.19–0.27. For thesis §11 in Phase 9.
- **Docker:** the backend image runs as the unprivileged user `app` (uid 10001). Checked with
  the CI smoke test run locally: four models loaded, only `bilstm` and `distilbert` in
  `model_errors`, a prediction saved in PostgreSQL, the SPA and a deep link served. The
  README, the compose file and thesis §3 say the default `POSTGRES_PASSWORD` is for local use
  only and how to set another (before the first start: PostgreSQL sets it when it creates
  the volume). A root `.gitignore` now keeps that `.env` out of git; it was not ignored.
- **Frontend bundle:** every page but Analyze is a `React.lazy` chunk. Opening the app
  downloads 318 kB of JavaScript instead of 766 kB (minified; 105 instead of 233 kB
  compressed). Recharts (348 kB) comes with the first chart page, and Vite's 500 kB warning
  is gone. A skeleton shows while a page downloads. A failed download, for example in a tab
  left open across a redeploy, would have blanked the whole app; `PageErrorBoundary` shows
  "This page could not be shown…" with a **Reload page** button instead, cleared by
  navigating away. Checked behind nginx in Edge (light and dark, 1440 and 390 px): chunks
  load on demand, a deep link works, assets are cached as immutable, a held-back chunk shows
  the skeleton and a blocked one the notice, after which the next page works; no console
  errors otherwise.
- **From Phase 4:** Punkt now treats Gov., Atty., Rev., Sgt., Capt. and similar titles as
  abbreviations (`extract.TITLE_ABBREVIATIONS`), so "New Jersey Gov. Chris Christie" is no
  longer cut in two. Run offline over the news evaluation's 100 articles, the fix changes
  the claims of three of them (and the sentence count of a fourth); the sanity, robustness
  and real-fact inputs do not change. `claim_check_eval.json` and the review sheet were
  **not** rerun: a rerun from the cache would no longer measure the uncached time per
  article, a fresh run takes about 2.5 hours (minutes with contact details in
  `CLAIM_CHECK_USER_AGENT`), and Phase 7 would need another one. Suggested: rerun the news
  part once, after the Phase 7 and User-Agent decisions and before marking the review sheet.
  *To confirm.*
- **Not done, because they change existing endpoints (rule 6):**
  - `/health` database check. Proposal: add `"database": "ok"` or `"unavailable"` (a
    `SELECT 1`) and keep status 200, so the response reports the database without failing
    the container's healthcheck. The alternative, 503 without a database, makes Docker mark
    the API unhealthy while PostgreSQL is down (and `docker compose up --wait` fail).
    *To confirm.*
  - `/stats` returns `avg_confidence` as 0–100 and `/analytics` as 0–1. `docs/API.md` states
    both scales, and no frontend page calls `/stats`. Making it 0–1 changes an existing
    response. *To confirm.*
- **Still open from Phase 3:** Compare's agreement banner (green/amber/red) and the red
  delete buttons are unchanged. *To confirm* whether they should follow the palette.
- **Code freeze:** not yet, as Phases 6 and 7 wait for your decisions (Phase 6 was done in
  part afterwards, on `feature/truth-eval`).
- **Tests:** backend 270 (one new extraction test; CI runs 255 of 269), frontend 106 (new
  `Layout.test.jsx` and `PageErrorBoundary.test.jsx`); lint and build pass.

The phase as planned:

- `/health`: add a database check (the claim-module status comes in Phase 2). Keep the
  response useful for the Docker healthcheck and the CI smoke test; adjust the compose
  healthcheck if needed.
- `/stats` returns `avg_confidence` as 0–100 while `/analytics` uses 0–1: make them
  consistent or document clearly; update the frontend and tests.
- `cross_dataset.json`: Brier score for every model, not only DistilBERT.
- Backend Docker image: run as a non-root user. Compose: document a non-default
  `POSTGRES_PASSWORD`.
- Remove dead files: `backend/models/*.pkl`, `ml_models/tfidf_vectorizer.pkl`, legacy
  LSTM/BERT stubs (if not done in Phase 5), and `python-multipart` if nothing uses it
  (verify with a search first).
- Frontend bundle: code-split the heavy pages (Recharts) with `React.lazy`.

Code freeze at the end of this phase.

---

## Phase 9. Documentation and thesis text (after the code freeze)

Done on 17 December 2026, except what waits for decisions (branch `feature/docs`, stacked on
`feature/tuning`; written while you were away, so the points marked *to confirm* need your
OK).

- **Defence demo** (new `python -m train.demo` → `ml_models/demo.json`; `tests/test_demo.py`,
  3 tests): 7 synthetic articles through every loaded style model and the claim check. D1/D2
  are the real-fact pair R1 (Amazon, Atlantic/Pacific), D3 a tabloid Great Wall claim, D4 is
  robustness case B1, D5 a wire report with the MMR–autism claim, D6/D7 a negation pair
  (Iceland is / is not an island). The script uses the API's own cache (`data/cache/`, not
  `data/cache/eval/`), so the API answers these articles without requests. Key claims:
  SUPPORTED for D1 and D6, CONTRADICTED for D2, D3, D5 and D7; D4 gets only
  NOT_ENOUGH_EVIDENCE; the style models say FAKE for D3 only. Checked through the API from
  the cache: the same verdicts and top evidence for all seven, no request sent, 0.2–1.0 s
  per article (the computer was still online: *please rehearse once offline*).
  `docs/DEMO.md` has the articles, the expected output, the preparation
  (`CLAIM_CACHE_MAX_AGE_DAYS=3650` in `backend/.env`, because entries older than 30 days
  are refetched first) and honest notes: the examples are chosen; D3 and D5 come from three
  debunked claims that were tried (the third, "ten percent of the brain", got
  NOT_ENOUGH_EVIDENCE because its search term was just "Humans"); D6/D7 rest on indirect
  passages. *To confirm:* the choice of articles.
- **Thesis** (`docs/THESIS_ARCHITECTURE.md`), the claim check everywhere it was missing:
  §1 (a paragraph, objective 6, the findings; objective 1 now names the BiLSTM), §2 (F12,
  F13; N3 time; N6 renamed "Privacy", with the services; N8 pinned revisions), §3 (the
  architecture diagram with `claims.py`, `services/claims/`, Wikipedia, the cache and
  `claim_checks`; a new pipeline diagram; the Docker image has no claim check, 469 MB of
  models), §4 (technology row; why there is no overall score), §5 (`claim_checks`,
  migration 0003, its ER entity; "Only predictions are stored" fixed; `bilstm` added to
  the model list), §6 (the test material; FEVER and FakeNewsNet not used, with reasons),
  §9 (method, with the decision table), §10 (evaluation method), §11 (sanity set,
  Northbridge, the real-fact pairs with both signals side by side, news, LIAR, time; also
  the out-of-domain Brier scores left for Phase 9 in Phase 8's note), §13 (structure
  diagram, claim-check bullet, 404/503/504 rows), §15 (claim-check test row, counts),
  §16 (seven new limitations, among them that neural training is not bit-for-bit
  reproducible: the seeds are fixed, PyTorch's deterministic GPU algorithms are not
  forced), §17 (FEVER, tuning, better evidence and results in the UI instead of
  "claim-level checking"), §18 (claim-check row). The intro lists every results file the
  text cites. FEVER is described as not used: *to confirm*; if you choose it later, §6,
  §10, §11, §16 and §17 need an update, and the review marks change §11 and §16.
- **Numbers without a results file are left out:** the development figures behind the
  relevance threshold (a code comment) and the number of news articles the "Gov." fix
  changes (an offline check in Phase 8) are described without numbers.
- **Other docs:** README (DEMO.md link, the real-fact pairs, the demo command, a
  `test_demo.py` row, 300 tests), CLAUDE.md (the demo command, DEMO.md, progress).
  USER_MANUAL and API.md needed no change: neither the UI nor the API changed.
- **Tests:** backend 300 (299 passed, 1 skipped as before); without torch, as in CI, 285
  passed and 14 skipped of 299; frontend 106 passed, lint clean (frontend unchanged).
- **Still open, waiting for you:** FEVER and the review marks (Phase 4); rerunning the news
  part after the User-Agent decision (Phase 8); the LIAR and claim-check results on the
  Models page (a new `/models` key, rule 6); the `/health` database check and the `/stats`
  scale (Phase 8); the Compare banner and delete-button colours (Phase 3); FakeNewsNet
  (Phase 6); pushing `feature/docs` and merging the stacked branches.

The phase as planned:

Update, with verified numbers only:

- `docs/THESIS_ARCHITECTURE.md`:
  - §1 objectives: the system now gives two separate signals.
  - §3 architecture: claim-checking pipeline diagram (Mermaid).
  - §4 technology choices: NLI model, retrieval, why no single truth score.
  - §5 database: `claim_checks` table if added.
  - §6 datasets: FEVER, LIAR, FakeNewsNet PolitiFact, licences, label mappings.
  - §9 algorithms: BiLSTM; NLI.
  - §10 method: claim-check evaluation, threshold tuning, significance tests.
  - §11 results: claim-check results (FEVER as a best case, the news-article check), the
    Northbridge and real-fact cases with both signals side by side, truth-labelled table,
    BiLSTM. The confidence intervals are there since Phase 1; update them if Phase 7
    retrained.
  - §16 limitations: evidence coverage, live Wikipedia vs FEVER dump, 2016–17 articles
    checked against today's Wikipedia, NLI errors, claim extraction is rule-based,
    latency, DistilBERT training is not bit-for-bit reproducible.
  - §17 future work and §18 implemented vs planned: update.
- `README.md` (features table, results), `docs/API.md`, `docs/USER_MANUAL.md` (quote the
  real UI labels; say which outside services receive the text when the claim check
  runs), `CLAUDE.md` (new modules, commands, conventions).
- Test counts and numbers in sync everywhere.
- A short `docs/DEMO.md`: 5–6 prepared articles for the defence (a wire-style real story,
  a tabloid false story, a wire-style false claim about real facts where the two signals
  disagree, the Northbridge B1 case, a famous debunked claim, a negation pair), the
  expected output of both signals, and how to run the demo offline from the retrieval
  cache.

---

## Fallback if time runs short

If Phase 4 is not finished by about 25 January: drop the Fact Check API, keep Wikipedia +
NLI, report FEVER oracle evidence and the news-article check (Phase 4, step 2) only, and
move Phases 6–8 to "future work". The thesis is still complete with Phases 1–5 and 9.

---

## Definition of done

- Backend and frontend tests, lint and build pass; CI is green without torch.
- `/verify-claims` works locally with the NLI model; the API still starts without it.
- The negation pair gives opposite stances with the same evidence; B1 is not SUPPORTED;
  the real-fact cases and the news-article check are reported with both signals,
  whatever the result.
- Confidence intervals, McNemar tests and calibration are in `significance.json` and in
  the thesis.
- Every number in the docs comes from a JSON file produced by a script in `backend/train/`.
- The UI never presents one combined truth score.
