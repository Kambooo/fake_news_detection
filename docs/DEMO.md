# Defence demo

The seven prepared articles below show the system's two signals side by side:

- **Style models.** P(unreliable-source style) is a probability per model, learned from publisher labels.
- **Claim check.** It gives a verdict per claim, with evidence from Wikipedia.

Both signals are described in the [thesis documentation](THESIS_ARCHITECTURE.md) (§9–§11).

**Where the expected output comes from.**
- The values are those in `backend/ml_models/demo.json`. `python -m train.demo` wrote that file on 17 December 2026, using the served models and the default claim-check settings, except for a longer time limit per article (for the first run).
- The same day, the API gave the same claim verdicts and the same top evidence for all seven articles from its cache.
- Style values are shown as the application shows them: percentages with one decimal.

**About the articles.**
- All seven are synthetic, written for this project. None is a real news report.
- D1, D2 and D4 are cases from the evaluation, so their results agree with thesis §11.

## Before the defence

The demo needs the local setup (README, Option 2) with the optional BiLSTM, DistilBERT and claim check installed (README, sections "Optional: …"). The Docker stack has none of the three.

1. **Fill the evidence cache, once, while online.** From `backend/`, with the virtual environment active:

   ```powershell
   python -m train.demo
   ```

   The script does the following:
   - runs the seven articles through every loaded style model and the claim check;
   - stores Wikipedia's answers in `backend/data/cache/`, the API's own cache. The folder is git-ignored, so it exists only on the computer where the script ran (on 17 December 2026, the development computer);
   - rewrites `backend/ml_models/demo.json`.

   On the first run every request waits for Wikipedia's limit of 10 requests a minute, so it takes a few minutes. On 17 December 2026 it sent 23 requests. Later runs read the cache and send none.

   Wikipedia changes over time. If `git diff backend/ml_models/demo.json` then shows other verdicts than below, the new file holds the expected output.

2. **Keep the cache valid.** By default, a cached answer older than 30 days is stale. For a stale answer the API asks Wikipedia first, with each request waiting its turn of 6.5 s, and uses the old answer only if that request fails. Offline, every check then becomes slow. Online, a changed page can change a verdict. For the defence, add this line to `backend/.env`:

   ```
   CLAIM_CACHE_MAX_AGE_DAYS=3650
   ```

3. **Rehearse offline.** Start the application (next section), disconnect from the internet and run all seven articles once.

   This was checked on 17 December 2026, but with the computer still online:
   - the API answered all seven from the cache without sending a request (no warnings, and the cache did not grow);
   - each article took 0.2–1.0 s on the GTX 1660 (the first one after start-up was the slowest).

## Running the demo

1. Start PostgreSQL (the Windows service), then the API and the frontend:

   ```powershell
   cd backend; venv\Scripts\Activate.ps1; uvicorn app.main:app   # API on http://127.0.0.1:8000
   cd frontend; npm run dev                                        # second terminal: http://localhost:5173
   ```

2. Open http://127.0.0.1:8000/health and check two fields:
   - `models_loaded` lists all six models;
   - `claim_check` says `"available": true`.

3. For each article:
   1. Open **Analyze article** and paste the text.
   2. Choose a model and click **Analyze article**.
   3. Under the result, click **Check claims**.

   Both signals then appear on one page, kept apart. **Compare models** → **Compare All Models** shows all six style models at once. The **Claim check** page runs the claim check on its own.

4. Every prediction and claim check is saved. Afterwards they are listed on the History page and among the saved checks on the Claim check page, where they can be deleted.

## The articles

### D1 and D2: one wire report, with a true and a false key claim

```
SAO PAULO (Reuters) - Brazil will expand river patrols on the Amazon to fight illegal gold mining, the environment ministry said on Monday. The Amazon flows into the Atlantic Ocean. The ministry said the patrols would start in March and cover 1,500 kilometres of the river. Environmental groups welcomed the plan.
```

D2 is the same text with "Pacific Ocean" instead of "Atlantic Ocean".

- **Style.** Every model says REAL for both versions, with P(unreliable-source style) from 0.4% to 15.3%. The false sentence moves no model by more than about 3 points: Naive Bayes moves most, and it even drops, from 14.5% to 11.4%.
- **Claim check.** 3 of the 4 sentences are checked.
  - D1: "The Amazon flows into the Atlantic Ocean." is **Supported** by a passage of the article "Amazon River" ("…the flow it finally discharges into the Atlantic Ocean…"). P(supports the claim) is 99.8% and the similarity is 0.64.
  - D2: the Pacific version is **Contradicted** by the same passage, with P(contradicts it) 99.6%.
  - In both versions the patrols (checked without "the environment ministry said") and their start in March get **Not enough evidence**.
- **What it shows.** The style models cannot tell the two versions apart. The claim check can, when Wikipedia covers the claim.

### D3: tabloid style, false claim

```
WOW. You won't believe what they are hiding from you!!! The Great Wall of China is visible from the Moon with the naked eye. The so-called experts will never admit it. Share this before it gets deleted!
```

- **Style.** All six models say FAKE, from 79.3% (Naive Bayes) to 99.4%.
- **Claim check.** One of the 5 sentences is a claim. The other four are skipped as too short, starting with a pronoun, without a name, number or date, and boilerplate (the share prompt). The claim is **Contradicted** by "The Great Wall of China cannot be seen by the naked human eye from the Moon…", from "Great Wall of China". P(contradicts it) is 99.8% and the similarity is 0.80.
- **What it shows.** Both signals object, for different reasons. The style models react to the wording ("WOW", "!!!", "Share this"); the claim check reacts to the evidence.

### D4: an absurd claim in wire style (robustness case B1)

```
NORTHBRIDGE - The Northbridge city council on Tuesday approved a $12 million budget to build a wall that blocks radio signals from space, voting 7 to 2 after a three-hour debate, officials said. Mayor Ellen Park said the wall would stop satellites from reading residents' thoughts over the next two years. "These protections are long overdue," Park told reporters after the vote. Council member David Ruiz, who voted against the plan, said the city should first audit its existing contracts. The budget takes effect on July 1, a city spokeswoman said in a statement.
```

- **Style.** All six models say REAL, from 0.5% to 10.0%.
- **Claim check.** 4 claims are checked, and all four get **Not enough evidence**. Northbridge is fictional, so the closest passages come from articles about other places and people: "Northbridge, New South Wales", a page that mentions Ellen DeGeneres, a Mexican bishop named Ruiz and the "Union budget of India". None is close enough, or clear enough, to decide.
- **What it shows.** The style models call the article REAL: it is written like a wire report, and they do not react to the claim (thesis §11). "Not enough evidence" means the check found nothing to decide with; it does not mean the claim is true. No source covers the claim, so the check cannot refute it.

### D5: a famous debunked claim in a neutral report

```
Health officials will start a new campaign to raise vaccination rates among young children, the health ministry said on Monday. The MMR vaccine causes autism in young children. The campaign will run in schools and clinics from September, the ministry said.
```

- **Style.** All six models say REAL, from 0.4% to 32.9% (Naive Bayes is the highest).
- **Claim check.** "The MMR vaccine causes autism in young children." is **Contradicted** by "There is no evidence of an association between MMR immunization and autistic spectrum disorders…", from "MMR vaccine". P(contradicts it) is 99.6% and the similarity is 0.84. The campaign sentence gets **Not enough evidence**. The opening sentence is skipped: what the ministry said ("Health officials will start a new campaign…") has no name, number or date.
- **What it shows.** The style models judge the wording, and the claim check judges the claim.

### D6 and D7: a negation pair

```
Iceland will open a new ferry route to the Faroe Islands next summer, the transport ministry said on Wednesday. Iceland is an island in the North Atlantic Ocean. The route will run twice a week from May to September, the ministry said.
```

D7 adds one word: "Iceland is not an island in the North Atlantic Ocean."

- **Style.** Both versions are REAL for every model. The "not" moves no model by more than 1.7 points (Linear SVM: 3.8% → 5.5%).
- **Claim check.** Both verdicts are decided by passages from the article "Atlantic Ocean":
  - D6's claim is **Supported**, with P(supports the claim) 98.3%;
  - D7's claim is **Contradicted**, with P(contradicts it) 99.5%.
  - In both versions the ferry route and its timetable get **Not enough evidence**.
- **What it shows.** Negation barely registers for the style models (thesis §11). The claim check reverses its verdict.
- **Caveat.** Both verdicts are right, but the evidence is indirect (see below).

## Expected output at a glance

Style values are P(unreliable-source style) per model; a model says FAKE from 50%. LR = Logistic Regression, SVM = Linear SVM, RF = Random Forest, NB = Naive Bayes.

| Article | LR | SVM | RF | NB | BiLSTM | DistilBERT | Claim check | Key claim |
|---|---|---|---|---|---|---|---|---|
| D1 | 2.7% | 1.5% | 15.3% | 14.5% | 0.8% | 0.4% | 3 claims of 4 sentences: 1 supported, 2 not enough evidence | Supported |
| D2 | 2.6% | 1.3% | 14.3% | 11.4% | 1.1% | 0.4% | 3 claims of 4 sentences: 1 contradicted, 2 not enough evidence | Contradicted |
| D3 | 99.4% | 99.2% | 96.7% | 79.3% | 93.8% | 99.4% | 1 claim of 5 sentences: 1 contradicted | Contradicted |
| D4 | 5.1% | 4.5% | 10.0% | 10.0% | 8.7% | 0.5% | 4 claims of 5 sentences: 4 not enough evidence | – |
| D5 | 2.9% | 1.3% | 18.0% | 32.9% | 0.7% | 0.4% | 2 claims of 3 sentences: 1 contradicted, 1 not enough evidence | Contradicted |
| D6 | 3.0% | 3.8% | 11.7% | 12.0% | 0.2% | 0.4% | 3 claims of 3 sentences: 1 supported, 2 not enough evidence | Supported |
| D7 | 3.9% | 5.5% | 13.3% | 12.2% | 0.2% | 0.4% | 3 claims of 3 sentences: 1 contradicted, 2 not enough evidence | Contradicted |

## What to say if asked

- **The examples were chosen.** The demo shows what each signal can do, not how often it does it. On 599 claims from 100 test articles, 90.5% got Not enough evidence (thesis §11).
  - D3 and D5 were picked from three debunked claims that were tried.
  - The third, "Humans use only ten percent of their brains.", got Not enough evidence. It has no name or year, so its search term became just "Humans", and the closest passage had a similarity of only 0.39.
- **The evidence for D6 and D7 is indirect.**
  - D6 is supported by a passage about how Iceland formed 62 million years ago and the opening of the North Atlantic.
  - D7 is contradicted by a list of fishing subareas of the Northeast Atlantic that includes "Iceland and Faroes Grounds".
  - Neither passage says that Iceland is an island. The NLI model inferred the verdicts from weaker statements. This is the reason to read the evidence before relying on a verdict.
- **The dateline in D4.** The first D4 claim starts with "NORTHBRIDGE -". Like the text cleaning for the style models, claim extraction leaves out only datelines of the form "CITY (Reuters) -" or "CITY —" (with a dash), not one with a hyphen.
- **Speed.**
  - From the cache: 0.2–1.0 s per article through the API on the GTX 1660.
  - On a CPU: slower. Cached articles with 8 claims took 7.3 s on average (`claim_timing.json`), and the demo articles have 1–4 claims each.
  - A new article needs Wikipedia. A first check of 8 claims took 97 s on average at 10 requests a minute (`claim_timing.json`), so the API's limit of 90 s per article can stop it early. Offline, it fails with "Wikipedia could not be reached. No evidence could be retrieved; try again later."
- **A verdict is not a fact-check.**
  - The thresholds are defaults, not tuned.
  - On 40 author-written claims about well-known facts, the check decided 27, all correctly, and answered Not enough evidence for the other 13.
  - Its verdicts on claims from news articles have not been checked by hand yet.
  - The two signals are never combined into one score.
