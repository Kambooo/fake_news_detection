# User manual

This manual explains how to use the Fake News Detection web application. To install and start it, see the [README](../README.md#installation). Once it is running, open http://localhost:5173 in a browser.

> **Read this first.** The application estimates whether an article's *wording* resembles fake or real news from its training data. It does not check facts, and it can be wrong, especially on articles unlike its training data (English-language US politics and world news from the mid-2010s). The optional [claim check](#claim-check) compares single claims with Wikipedia; it is not a fact-check either. Use a result as a hint for further checking, never as proof.

## Contents

- [Navigation and theme](#navigation-and-theme)
- [Analyze an article](#analyze-an-article)
- [Compare models](#compare-models)
- [Explainability](#explainability)
- [Claim check](#claim-check)
- [Dashboard](#dashboard)
- [Analytics](#analytics)
- [History](#history)
- [Model performance](#model-performance)
- [About & methodology](#about--methodology)
- [Reading the results](#reading-the-results)
- [Troubleshooting](#troubleshooting)

## Navigation and theme

The sidebar on the left groups the pages:

- **Analyze:** Analyze article, Compare models, Explainability, Claim check
- **Insights:** Dashboard, Analytics, History
- **Reference:** Model performance, About & methodology

On a narrow screen the sidebar is hidden; open it with the menu button at the top, and close it with the × button or Escape. The sun/moon button switches between the light and dark theme; the choice is remembered in this browser.

## Analyze an article

Classifies one article with one model and saves the result to the history.

1. Paste the article text into the text box. Use the full article body: the text must be between 20 and 50,000 characters, and longer articles give more reliable results than a headline alone.
2. Choose a **Model**. Logistic Regression is selected by default. DistilBERT scored best in testing; of the other five, Logistic Regression and the Linear SVM scored best, about equally (see [Model performance](#model-performance)). The BiLSTM and DistilBERT are optional: if the server does not have one installed, it is listed as, for example, **DistilBERT (not available)** and cannot be selected. DistilBERT reads only about the first 200 words of an article and the BiLSTM about the first 300. DistilBERT is also slower, especially without a graphics card.
3. Click **Analyze article**.

The result has two separate parts. **Writing style** shows:

- the **verdict**, FAKE or REAL;
- **P(unreliable-source style)**, the model's probability of FAKE, as a number and on a bar whose line marks 50%: above the line the model says FAKE. A reminder says what it means: "P(unreliable-source style) is how strongly the wording resembles the articles from unreliable sites in the training data; above 50% (the line) the model says FAKE. The labels come from the publishing site, so it is not the chance that the claims are false. A false claim written like a news agency report is still judged REAL: check the claims for the facts." (**check the claims** jumps to the claim check);
- for a text that reads like a chat message or a personal post rather than an article (for example written in the first person about a friend or relative, with chat words such as "lol" or "tbh", or with sentences in lower case), a notice: **This reads like a personal message, not a news article**. The style models learned the writing of news sites only, so informal wording pushes them towards FAKE whether the text is true or not. Read the style verdict as “not written like a reliable news site” and use the claim check for the facts. It lists what it found, for example **Found: written in the first person; about friends or family.** The notice changes no score;
- the **words behind the verdict**: the terms in the article that pushed the model towards FAKE or towards REAL most strongly;
- a line confirming the result was saved to the history, with the processing time and a link to compare all models.

**Claim check** offers a second, separate signal: click **Check claims** to check the article's factual claims against Wikipedia (see [Claim check](#claim-check) for what is sent where and how to read the result). It runs only when you click the button, checks the text you analyzed, and never changes the writing-style verdict. Afterwards the button reads **Check claims again**; analyzing another article clears the claim check.

After a claim check, a box **Reading both signals** at the top of the result says what the two signals mean together. It never combines them into one score:

| Writing style | Claim check | The box says |
|---|---|---|
| REAL | at least one claim contradicted | **Written like a reliable source, but Wikipedia contradicts 1 claim**: a false claim in a news agency's style still looks REAL to the style models; read the contradicting passage, and if it is about the same event, person and date, the claim is likely false |
| FAKE | claims supported, none contradicted | **Written like an unreliable source, but Wikipedia supports 2 claims**: informal or tabloid wording makes the models say FAKE even when the facts are right |
| FAKE | at least one claim contradicted | **Both signals raise doubts**: a contradiction on news is often about another event or date, so it is a reason to check the claim, not proof |
| REAL | claims supported, none contradicted | **Written like a reliable source, and Wikipedia supports 2 claims**: evidence for those claims only |
| either | nothing decided | **The claim check found no evidence either way, so only the style verdict remains**: the style verdict says how the text is written, not whether it is true |

## Compare models

Runs every available model on the same article: the four classical models, and the BiLSTM and DistilBERT if they are installed. Models that are not installed are listed under **Not loaded**.

1. Paste the article text.
2. Click **Compare All Models**.

The summary line at the top says whether the models agree:

- **All 6 models agree** (fewer when an optional model is not installed): every model gave the same verdict.
- **Models disagree – majority says …:** most models chose one verdict; the numbers in brackets give the votes, for example "4 of 6".
- **Models are split evenly – no consensus:** as many models say FAKE as REAL (three and three, or two and two). This can only happen with an even number of models: six, or four without the optional ones.

The summary also gives the average P(unreliable-source style) across models. The table lists each model's verdict, its **P(unreliable-source style)** (the probability of FAKE, on a bar with a line at the 50% threshold) and its processing time. On a screen narrower than 1024 pixels the bar and the processing time are left out, so the table fits without scrolling sideways. A note under the table explains that this is not the chance that the claims are false, and that a model far from the line can still be wrong. Each model's result is saved to the history, marked as a **Comparison**, so you can later include or exclude comparisons in the history and analytics. For a personal message the page shows the same notice as **Analyze article** ("This reads like a personal message, not a news article").

Disagreement is normal for articles that the models find ambiguous. The section **Why can models disagree?** on the page explains the reasons. When the models disagree, treat the result as uncertain.

## Explainability

Shows why a model reached its verdict. Nothing on this page is saved.

**Explain an article.** Paste an article, choose a model and click **Explain**. The page shows the verdict and the strongest FAKE and REAL terms, and highlights those words **in the article**. Words pushing towards FAKE are marked in orange with a solid underline, words pushing towards REAL in blue with a dotted underline. Random Forest does not give a direction for each word, so its highlighted words are only the most influential ones. For the BiLSTM and DistilBERT the words are estimated from how sensitive the model was to each word (an approximation), and only words from the part of the article the model reads can appear: about the first 300 words for the BiLSTM, about the first 200 for DistilBERT.

**What each model learned overall.** Choose a model to see the terms it weights most heavily, independent of any article. The BiLSTM and DistilBERT are not in this list: they have no fixed weight per word, so they are explained per article only. Weights are on different scales for different models, so compare the order of the terms between models, not the numbers. These lists show what the models really respond to: many terms are names, topics or traces of particular websites rather than signs of falsehood (see [Reading the results](#reading-the-results)).

## Claim check

Checks an article's factual claims against Wikipedia. Each claim gets its own verdict with the evidence behind it. This is a second signal, separate from the writing-style models: it never changes their verdict, and there is no overall verdict for the article. The same check is available on the Analyze article page after a prediction.

**What is sent where.** The check runs only when you click **Check claims**. It sends search terms taken from the article's claims (names, a year or keywords) to Wikipedia. If the server has a key for Google Fact Check Tools, each checked claim is also sent there; the note next to the button says which services the server uses. The article and the result are saved on the server, not in the prediction history.

1. Paste the article into the text box.
2. Click **Check claims**.

While the check runs, the page shows **Checking claims…** and the seconds elapsed. The first check of an article can take over a minute, because Wikipedia limits how many requests it answers per minute; claims checked before come from the cache in seconds. By default a check stops after 90 seconds, and the claims it did not reach are reported as not checked.

The result shows:

- a summary such as **3 claims checked**, with the number of claims per verdict, the number of sentences and of check-worthy sentences, which sentences were skipped and why (for example "opinion", "quote only" or "no name, number or date"), and the time the check took. By default at most 8 claims are checked: those with the most names, numbers and dates;
- warnings when a source could not be reached, for example "Wikipedia could not be reached; older cached results were used.";
- the article, with each checked claim underlined in the style of its verdict. Hovering over a claim shows its verdict, and the small number after it jumps to the claim's card;
- a card for each claim: the verdict, the sentence, and the part that was checked if it differs (**Checked: "…"**; for "X said that Y" only Y is checked, and framing such as "BREAKING:" or "a study has found that" is left out), followed by the evidence.

**Personal messages.** First-person sentences are normally skipped, because an encyclopedia cannot confirm what someone thinks or did. When the whole text reads like a personal message, its claims are taken from what it states instead: "my cousin reminded me last night that Mount Everest is the highest mountain on Earth" is checked as **Mount Everest is the highest mountain on Earth.**, without the framing, chat words and personal remarks such as "i had no idea it was that old!!". The result then says: "Read as a personal message: each claim is what the message states, without the framing around it (“my cousin told me that …”, “lol”)."

| Verdict | Icon | Underline | Meaning |
|---|---|---|---|
| **Supported** | check mark | solid | A Wikipedia passage close to the claim says the same |
| **Contradicted** | cross | wavy | A passage close to the claim says the opposite |
| **Not enough evidence** | question mark | dotted | No close passage decides, or the passages disagree (**Conflicting evidence**) |

Each card shows the passage that **Decided the verdict**, or the closest passage when none did; **All evidence (n)** opens the others. Each passage comes with its source and a link to it, and below it **P(supports the claim)**, **P(contradicts it)** and its **similarity** to the claim. Passages marked **Too far from the claim to decide** are too dissimilar to count. **How these verdicts are made** gives the thresholds and the models used.

**Number check.** When a passage about the claim's subject gives another value for a length, a temperature or the year of an event in the claim, a line below the passage says so, for example **Number check (boiling point): the claim says 50 °C; this passage says 100 °C, 212 °F.** or **Date check (“fell”): the claim says 1975; this passage says 1989.** Lengths may differ by up to 10% and temperatures by 2 °C; years must match. If the passage is close enough to the claim to decide, the line ends with **This counts as a contradiction.**, or with **Shown only: on this server the number check does not decide.** when the server is set only to show it (`CLAIM_NUMBER_CHECK`).

**Reading the verdicts.** "Not enough evidence" is common, especially for recent or local news, and does not mean that the claim is false. The model that compares a claim with a passage makes mistakes: for example, it judged "The Eiffel Tower in Paris was completed in 1889 for the World's Fair" contradicted by a passage about the plan to dismantle the tower in 1909. Read the evidence before relying on a verdict. Check a **Contradicted** verdict most carefully: on real news the contradicting passage is often about a different event, person or year than the claim, and the result says so under the claims.

**Saved claim checks.** The list below the result shows the ten newest checks with their verdict counts. **Open** shows a saved check again with its article; **Delete** deletes the check and its article after you confirm.

## Dashboard

An overview of the saved predictions. The filters above the figures narrow them:

- **Date range:** Last 7 days, Last 30 days, Last 90 days, **All time** (the default) or **Custom**, which shows **From** and **To** date fields. Dates are in UTC and both days are included.
- **Model:** **All models** or one model.

The filters apply to the tiles, the FAKE vs REAL share, **Model usage** and **Recent predictions**. They do not apply to **Models available** or **Model performance**, which describe the trained models, not the saved predictions. When nothing matches, the page says "No predictions match these filters." The **Analytics** page has the daily chart and also filters by source.

The page shows:

- tiles with the total number of predictions, how many were labelled FAKE and REAL, the **Average confidence in the verdict** (each model's probability for the verdict it gave, averaged) and the number of models available;
- the share of FAKE and REAL verdicts;
- **Model usage:** saved predictions per model, split by verdict;
- **Model performance:** each model's F1 score on the test set;
- **Recent predictions:** the latest five entries, each with its P(unreliable-source style).

Click **Refresh** to reload the figures for the current filters after making new predictions in another tab.

## Analytics

Charts of the saved predictions, with filters at the top:

- **Period:** Last 7 days, Last 30 days, Last 90 days, All time, or Custom (then choose **From** and **To** dates).
- **Model:** all models or one model.
- **Source:** all predictions, **Single predictions** only (from Analyze article), or **Comparisons** only.

The page shows totals with the **Average confidence in the verdict**, **Predictions per day** (stacked by verdict), **Predictions by model** and the **Confidence distribution** (how many predictions fell into each band of confidence in the verdict, from 50–60% to 90–100%). Confidence in the verdict is the model's probability for the verdict it gave: P(unreliable-source style) for FAKE, 100% minus it for REAL. Dates follow UTC.

Every chart has a **Show table** button that shows the same numbers as a table, which is useful for copying figures or when the colours are hard to tell apart.

## History

Every saved prediction, newest first. Dates are shown in your local time.

- **Search article text:** type a word or phrase; the list updates after you stop typing.
- **Verdict**, **Model**, **Source** and **Sort** (Newest first / Oldest first) narrow and order the list. **Clear filters** resets them.
- Use **Previous** and **Next** to move between pages, and **Per page** to show 10, 20, 50 or 100 entries.

The table shows a preview of the article, the verdict, the model, whether it was a single prediction or a comparison, the P(unreliable-source style), the processing time and the date. Claim checks are not listed here: see **Saved claim checks** on the [Claim check](#claim-check) page.

- Click the preview or **View** to open the full article and all details.
- Click **Delete** in a row, or in the details window, to delete one prediction.
- **Clear history** deletes every saved prediction.

Deleting asks for confirmation and cannot be undone. Deleted predictions also disappear from the Dashboard and Analytics.

## Model performance

The test results of each model, measured once after training on 12,438 articles the models had not seen:

- **Accuracy, precision, recall, F1, ROC-AUC** and **Brier score** in a table, and as dot plots for comparison. The dot plots use a zoomed axis, because the scores lie close together; the axis range is printed below each plot. The small ranges under accuracy and F1 in the table, and the lines through the dots, are 95% confidence intervals: they show how much each score depends on which articles happened to be in the test set. Most are narrower than the dots.
- **How certain are these numbers?** The buttons **Both test splits**, **ISOT** and **External (WELFake)** choose the test articles for this section:
  - **Is one model really better?** compares every pair of models with McNemar's test. **Only first right** and **Only second right** count the articles that only one of the two models classified correctly. **Significant** means the difference is unlikely to be chance (p below 0.05 after Holm's correction for the number of comparisons); **Not significant** means the test articles cannot tell the two models apart.
  - **Are the probabilities calibrated?** shows one small chart per model. Each dot is a group of articles with similar predicted probability of FAKE; on the dashed diagonal, a predicted 80% would mean that 80% of those articles really are fake. Larger dots hold more articles; a small dot stands for few articles and can lie far from the diagonal by chance. **Show table** lists the values.
  - **Confident mistakes** counts the errors each model made with a confidence of 90% or more.
  - A last note says how much accuracy changes without the test articles that closely resemble a training article.
- **Confusion matrices:** how many real and fake test articles each model labelled correctly and incorrectly.
- **Speed:** training time and the time to classify one article. The BiLSTM and DistilBERT were trained and timed on a graphics card (GPU) and the other models on the processor (CPU), so their times are not directly comparable.
- **Cross-dataset experiment:** how each model scores when trained on one dataset and tested on another. This shows how much accuracy drops on articles from sources the model has not seen.
- **Statements rated by fact-checkers:** the same models on 10,133 one-sentence statements that PolitiFact rated (the LIAR dataset), where *true* and *mostly true* count as REAL and *barely true*, *false* and *pants on fire* as FAKE. **Always FAKE** in the accuracy plot is what answering FAKE every time scores, and **Chance** in the ROC-AUC plot is guessing. The table gives each model's average P(unreliable-source style) for each rating. The models score close to these baselines: a writing style says little about whether a single claim is true.

What the measures mean:

| Measure | Meaning | Better |
|---|---|---|
| Accuracy | Share of test articles labelled correctly | Higher |
| Precision | Of the articles labelled FAKE, the share that really were fake | Higher |
| Recall | Of the fake articles, the share the model found | Higher |
| F1 | Balance of precision and recall | Higher |
| ROC-AUC | How well the probabilities rank fake articles above real ones | Higher |
| Brier score | Average error of the probabilities; also shows over- or under-confidence | Lower |
| ECE (expected calibration error) | Average gap between a model's confidence and how often it is right | Lower |

## About & methodology

Describes the datasets, how the text is cleaned, how the models were trained and evaluated, how the claim check works, and the limitations of the system. Its figures come from the same evaluation results as the Model performance page.

## Reading the results

- **P(unreliable-source style) is not the chance of being false.** A value of 90% means that the wording closely resembles the articles from unreliable sites in the training data. It does not mean that there is a 90% chance the claims are false, and 10% does not mean they are true.
- **The models judge style.** They learned the wording, topics and habits of the websites in their training data. A false article written in the style of a news agency can be labelled REAL, and a true article written informally can be labelled FAKE. In a test with 8 well-known facts, each model gave a text and its false version nearly the same score, and called most of the true facts FAKE when they were told like a chat message (DistilBERT all of them); the claim check got 12 of those 16 messages right and none wrong.
- **Check the highlighted words.** If the words behind a verdict are names, dates or website names rather than anything about the claims, the verdict says little about the article's truth.
- **Compare models.** If the models disagree, or P(unreliable-source style) is between 40% and 60%, the article is ambiguous for them.
- **Unfamiliar articles are risky.** Topics, periods, languages or formats (such as social-media posts) unlike the training data give less reliable results.
- **The claim check is a separate signal.** It looks at single claims, not at the article as a whole, and the two signals are never combined. A supported claim does not make an article reliable, and "not enough evidence" does not make it unreliable.

To check whether an article is true, consult the original sources and fact-checking organisations.

## Troubleshooting

| Message or symptom | Cause | What to do |
|---|---|---|
| Text must be at least 20 characters (or a too-long message) | The text must be 20–50,000 characters | Paste the full article body, or shorten it |
| The text contains no usable words after cleaning | After removing links, numbers, symbols and common words nothing is left | Paste ordinary English text |
| Model '…' is unavailable | That model failed to load on the server; for the BiLSTM or DistilBERT, usually because it is not installed | Choose another model; the administrator can check `/health` on the API and install the model as described in the README |
| Database unavailable | The server cannot reach PostgreSQL | Start the database (or the Docker stack) and try again |
| Could not load … Is the backend running? (or The claim check failed. Is the backend running?) | The API is not running or not reachable | Start the backend; check that it is on the address the frontend expects (`http://127.0.0.1:8000` by default) |
| This page could not be shown. If the app was updated while it was open, reloading the page loads the new version. | The page's code could not be downloaded: the app was updated while the page was open, or the connection to the frontend dropped | Click **Reload page** |
| Dashboard or Analytics are empty | No predictions saved yet, or the filters exclude them | Analyze an article, or widen the period and filters |
| The claim check is not available on this server: … | The server has the claim check switched off, or lacks its models or PyTorch; the message names the reason | The administrator can install it as described in the README (Optional: claim check) |
| Wikipedia could not be reached. No evidence could be retrieved; try again later. | Wikipedia did not answer, and none of the claims was in the cache | Try again later; the server needs internet access |
| The time limit of 90 s was reached: … claims were not checked. | The first check of an article waits for Wikipedia's limit on requests per minute | Run the check again: the claims already checked come from the cache. The administrator can raise Wikipedia's limit by adding contact details to the server's settings (README) |
