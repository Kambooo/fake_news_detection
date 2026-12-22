# Demo

The seven prepared articles below (and two optional texts, E1 and E2) show the system's two signals side by side:

- **Style models.** P(unreliable-source style) is a probability per model, learned from publisher labels.
- **Claim check.** It gives a verdict per claim, with evidence from Wikipedia.

Both signals are described in the [architecture documentation](ARCHITECTURE.md) (§9–§11).

**Where the expected output comes from.**
- The values are those in `backend/ml_models/demo.json`. `python -m train.demo` wrote that file on 19 December 2026, using the served models and the default settings of claim-check version 1.1, except for a longer time limit per article (for the first run). Version 1.0's file is kept in `backend/ml_models/claim_check_v1/`; it has the same verdicts, and with the relevance threshold of 0.4 that FEVER chose, one D4 verdict differed (below).
- The same day, the API gave the same claim verdicts and the same top evidence for all seven articles from its cache.
- Style values are shown as the application shows them: percentages with one decimal.

**About the articles.**
- All seven are synthetic, written for this project. None is a real news report.
- D1, D2 and D4 are cases from the evaluation (R1T, R1F and B1), and their verdicts agree with §11 of the architecture documentation. The evaluation keeps its own evidence cache, so its passages can differ: there, with the relevance threshold of 0.4, D4's budget sentence was contradicted by a passage from another page ("United States federal budget").

## Before the demo

The demo needs the local setup (README, Option 2) with the optional BiLSTM, DistilBERT and claim check installed (README, sections "Optional: …"). The Docker stack has none of the three.

1. **Fill the evidence cache, once, while online.** From `backend/`, with the virtual environment active:

   ```powershell
   python -m train.demo
   ```

   The script does the following:
   - runs the seven articles through every loaded style model and the claim check;
   - stores Wikipedia's answers in `backend/data/cache/`, the API's own cache. The folder is git-ignored, so it exists only on the computer where the script ran (on 17 December 2026, the development computer);
   - rewrites `backend/ml_models/demo.json`.

   On the first run every request waits for Wikipedia's limit of 10 requests a minute, so it takes a few minutes. On 17 December 2026 the first run sent 23 requests, and the run with version 1.1 sent 2 more, for D4's first claim, whose dateline version 1.1 leaves out. Later runs read the cache and send none.

   Wikipedia changes over time. If `git diff backend/ml_models/demo.json` then shows other verdicts than below, the new file holds the expected output.

2. **Keep the cache valid.** By default, a cached answer older than 30 days is stale. For a stale answer the API asks Wikipedia first, with each request waiting its turn of 6.5 s, and uses the old answer only if that request fails. Offline, every check then becomes slow. Online, a changed page can change a verdict. For the demo, add this line to `backend/.env`:

   ```
   CLAIM_CACHE_MAX_AGE_DAYS=3650
   ```

   The development computer's `backend/.env` has this line since 20 December 2026. Without it, an article checked offline with stale entries took 45 s instead of 0.8 s (D1, in the rehearsal below), and the result carried the warning "Wikipedia could not be reached; older cached results were used." The verdicts were the same.

3. **Rehearse offline.** Start the application (next section), disconnect from the internet and run all seven articles once.

   Rehearsed on 20 December 2026 with the API cut off from the network. Its outgoing requests went to a closed local port (`HTTPS_PROXY=http://127.0.0.1:9`, with `HF_HUB_OFFLINE=1`), and a request to Wikipedia from the same environment failed. The computer itself stayed online. Each article was analysed with Logistic Regression, compared across all six models and checked for claims, through the API calls the pages make:
   - every style probability and every claim verdict and top passage matched `demo.json`, for all seven articles;
   - there were no warnings, and the API's 108 cached answers were unchanged;
   - a claim check took 0.2–0.8 s on the GTX 1660, a prediction 0.05 s and a comparison of all six models 0.1 s;
   - the predictions and claim checks the rehearsal saved were deleted afterwards.

   Rehearsed again on 20 December 2026, after the casual-message changes and the *Reading both signals* box, in the same way:
   - all seven articles matched `demo.json` again, with no warnings; each was profiled as news (`text_profile`), so the personal-message notice does not appear;
   - the 32 texts of the casual probe (`train/casual_probe.py`, including E1 and E2 below) gave the verdicts, evidence pages and Logistic Regression scores of `casual_probe.json` offline;
   - the *Reading both signals* text of every article (below) was computed with the frontend's own `signals.js` from the API's answers;
   - the API's 195 cached answers were unchanged, and the 81 predictions and 39 claim checks the rehearsal saved were deleted.

   The frontend loads nothing from the internet (no web fonts or scripts); only the links to the Wikipedia evidence need a connection when clicked. The pages were clicked through on 20 December 2026 in Microsoft Edge, driven by Playwright, against a production build of the frontend. The API was cut off as above, and the browser refused every request that did not go to this computer:
   - *Analyze article* with D2 and Logistic Regression, then *Check claims*: *Reading both signals* says "Written like a reliable source, but Wikipedia contradicts 1 claim";
   - *Analyze article* with E1: the personal-message notice, the claim check's note on informal text, and "Written like an unreliable source, but Wikipedia supports 1 claim"; D5 with DistilBERT;
   - *Compare models* with D5 (six rows) and with E1 (the notice; 5 of 6 models say FAKE);
   - *Explainability* with D3 (16 words marked) and *Claim check* with D6 (1 supported, 2 not enough evidence, as in `demo.json`);
   - *Dashboard*, *Analytics*, *Model performance*, *About & methodology*, *History* (a row's details opened, then closed with Escape), the sidebar links and the dark theme.

   No request left the computer, and there were no console errors, failed API calls or error screens. Two tables were wider than a 1280-pixel window, so their last columns had to be scrolled to: *History* and the metrics table on *Model performance*. Both now fit at 1280 pixels and wider. The same click-through was then repeated at phone and tablet sizes (360 × 780, 390 × 844, 768 × 1024 and 1024 × 768, touch emulation on the phones, the menu drawer for navigation), again with no outside request and no error. It found three problems, now fixed:
   - on *History*, the hidden "Actions" column label sat outside the table's scroll box, so a phone laid the whole page out 874 pixels wide and zoomed it out;
   - the *Compare models* table cut off the scores at the screen's edge: below 1024 pixels it now leaves out the bar and the processing time, so verdict and score fit side by side;
   - the menu drawer's × overlapped the app's name; the drawer is wider now, and Escape closes it.

   No page is wider than the screen at any of these sizes. On a phone the wide tables (the statistics on *Model performance*, and *History*) scroll sideways inside their cards.

   On a phone it was run once more in the dark theme (and in the light theme for comparison), checking every visible text against the colour behind it (WCAG: 4.5:1, or 3:1 for large text). In the dark theme the white text on blue buttons and selected toggles (*Analyze article*, the date presets) had only 3.4:1, and in both themes a few blue texts on light-blue or grey tints, and the Explainability legend, were just under 4.5:1. Buttons now use a deeper blue (`--accent-fill`), the blue text colour was adjusted slightly in each theme, and the legend uses the normal text colour; no text is below the minimum any more in either theme, on the phone or at 1280 pixels. The Analytics chart also named months in the browser's language ("25 нояб.") and now uses English like the rest of the interface. The rows the click-through saved were deleted afterwards. Still click through once on the demo computer with Wi-Fi off: that checks its own browser, screen size and build, which this run could not.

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

   Both signals then appear on one page, kept apart. At the top of the claim-check result, a box **Reading both signals** says what the two mean together, in words and without a combined score (with Logistic Regression, the texts in the table at the end). **Compare models** → **Compare All Models** shows all six style models at once. The **Claim check** page runs the claim check on its own.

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
- **Claim check.** 4 claims are checked; the dateline "NORTHBRIDGE -" is left out of the first one. Northbridge is fictional, so the closest passages come from articles about other places and people: the page "Northbridge" (a list of places with that name), a page that mentions Ellen DeGeneres, a Mexican bishop named Ruiz and the "Union budget of India".
  - All four claims get **Not enough evidence**, the absurd one among them. For three of them no passage is close enough to decide (similarity below 0.5).
  - "The budget takes effect on July 1" is closest to a passage on the interim budget of India (similarity 0.57), which neither supports nor contradicts it.
- **What it shows.** The style models call the article REAL: it is written like a wire report, and they do not react to the claim (architecture documentation, §11). "Not enough evidence" means the check found nothing to decide with; it does not mean the claim is true. No source covers the claim, so the check cannot refute it, but it does not confirm it either.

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
- **What it shows.** Negation barely registers for the style models (architecture documentation, §11). The claim check reverses its verdict.
- **Caveat.** Both verdicts are right, but the evidence is indirect (see below).

### E1 and E2 (optional): a true fact told casually, and a false one in wire style

Two texts from the casual probe (`train/casual_probe.py`; expected output in `backend/ml_models/casual_probe.json`). They answer the question "what if a friend tells me something true, and a news agency something false?". Their evidence is in the API's cache, like the seven articles.

E1, a true fact in a personal message:

```
Watched a documentary with my dad yesterday and wow. Neil Armstrong became the first person to walk on the Moon in 1969, and they did it with computers weaker than my phone!! Seriously, go watch it
```

E2, a false version of the same fact as a wire report:

```
WASHINGTON (Reuters) - NASA on Thursday marked the anniversary of the first crewed Moon landing with an exhibition in Washington. Buzz Aldrin became the first person to walk on the Moon in 1975. The exhibition opens to the public next week.
```

- **Style.**
  - E1: FAKE for five models (Logistic Regression 99.5%, Linear SVM 99.1%, Random Forest 95.3%, Naive Bayes 75.2%, DistilBERT 98.9%); only the BiLSTM says REAL (24.7%). Under the verdict, the notice **This reads like a personal message, not a news article** appears, with "Found: written in the first person; about friends or family."
  - E2: REAL for five models (from 0.1% to 42.1%); only the Random Forest says FAKE (55.0%).
- **Claim check.**
  - E1 is read as a personal message ("Read as a personal message: …"): "Neil Armstrong became the first person to walk on the Moon in 1969" is checked without the documentary and the phone, and is **Supported** by a passage of "Neil Armstrong" ("He turned and set his left boot on the lunar surface at 02:56 UTC July 21, 1969…"; P(supports the claim) 99.2%, similarity 0.71).
  - E2's key claim is **Contradicted** by a passage of "Buzz Aldrin" ("…Aldrin set foot on the Moon … July 21, 1969 (UTC), nineteen minutes after Armstrong first touched the surface…"; P(contradicts it) 99.9%, similarity 0.70). The exhibition sentence gets **Not enough evidence**.
- **Reading both signals.** E1: "Written like an unreliable source, but Wikipedia supports 1 claim". E2: "Written like a reliable source, but Wikipedia contradicts 1 claim".
- **What it shows.** The style models judge how a text is written: the true message looks FAKE and the false report REAL. The claim check judges the claim, and the page puts the two side by side.
- **Caveat.** These are famous facts that Wikipedia covers well. On the casual probe as a whole, the claim check got 12 of 16 casual messages and 11 of 16 wire reports right, and 2 true wire claims wrong (architecture documentation, §11).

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

**Reading both signals** (the box after **Check claims** on the Analyze page, with Logistic Regression):

| Article | The box says |
|---|---|
| D1 | Written like a reliable source, and Wikipedia supports 1 claim |
| D2 | Written like a reliable source, but Wikipedia contradicts 1 claim |
| D3 | Both signals raise doubts: unreliable-source style, and 1 claim contradicted |
| D4 | The claim check found no evidence either way, so only the style verdict remains |
| D5 | Written like a reliable source, but Wikipedia contradicts 1 claim |
| D6 | Written like a reliable source, and Wikipedia supports 1 claim |
| D7 | Written like a reliable source, but Wikipedia contradicts 1 claim |
| E1 | Written like an unreliable source, but Wikipedia supports 1 claim |
| E2 | Written like a reliable source, but Wikipedia contradicts 1 claim |

With another model the box follows that model's verdict (for E2, the Random Forest says FAKE, and the box reads "Both signals raise doubts").

## Limits of the demo

- **The examples were chosen.** The demo shows what each signal can do, not how often it does it. On 599 claims from 100 test articles, 94.0% got Not enough evidence (architecture documentation, §11).
  - D3 and D5 were picked from three debunked claims that were tried, with version 1.0 of the claim check.
  - The third, "Humans use only ten percent of their brains.", got Not enough evidence. It has no name or year, so its search term became just "Humans", and the closest passage had a similarity of only 0.39.
- **The evidence for D6 and D7 is indirect.**
  - D6 is supported by a passage about how Iceland formed 62 million years ago and the opening of the North Atlantic.
  - D7 is contradicted by a list of fishing subareas of the Northeast Atlantic that includes "Iceland and Faroes Grounds".
  - Neither passage says that Iceland is an island. The NLI model inferred the verdicts from weaker statements. This is the reason to read the evidence before relying on a verdict.
- **The budget claim in D4.**
  - On FEVER, claims about subjects Wikipedia covers, a relevance threshold of 0.4 gave better scores (architecture documentation, §11). With it, "The budget takes effect on July 1" was **Contradicted**, wrongly, by a passage saying that India's budget takes effect on April 1 (P(contradicts it) 99.8%, similarity 0.497), and the same sentence was contradicted in all 5 robustness articles that contain it.
  - For claims Wikipedia does not cover, such as a fictional town's budget, the lower threshold lets passages about other subjects decide. That is why the served threshold stays at 0.5, as in version 1.0: the NLI model judges what a passage says, not whether it is about the same thing as the claim.
  - Version 1.0 also checked the first claim with its dateline, "NORTHBRIDGE -"; version 1.1 leaves out datelines with a hyphen too.
- **Speed.**
  - From the cache: 0.2–0.8 s per article through the API on the GTX 1660.
  - On a CPU: slower. Cached articles with 8 claims took 7.8 s on average (`claim_timing.json`), and the demo articles have 1–4 claims each.
  - A new article needs Wikipedia. A first check of 8 claims took 97 s on average at 10 requests a minute (`claim_timing.json`), so the API's limit of 90 s per article can stop it early. Offline, it fails with "Wikipedia could not be reached. No evidence could be retrieved; try again later."
- **A verdict is not a fact-check.**
  - The thresholds were chosen on FEVER, claims written from Wikipedia, not on news (the relevance threshold was then set higher, for claims Wikipedia does not cover).
  - On 40 claims about well-known facts, the check decided 29, 27 of them correctly, and answered Not enough evidence for the other 11. The two wrong verdicts contradicted true claims: that Alexander Fleming discovered penicillin in 1928, and that Albert Einstein was born in Germany.
  - Its verdicts on claims from 100 news articles were not reviewed by independent people: 12 of 17 SUPPORTED and 1 of 19 CONTRADICTED were correct (architecture documentation, §11). On news, a contradiction is usually about another event, person or date, so read its passage.
  - The two signals are never combined into one score; the *Reading both signals* box only says in words what they mean together.
- **Why not make the style models check facts?** Their training labels say which site published an article, not whether it is true, so they learn how reliable and unreliable sites write. No retraining on these labels changes that. Two rules for the claim check's contradictions (only from single sentences, only from the subject's page) were tried on FEVER and not adopted (architecture documentation, §11).
