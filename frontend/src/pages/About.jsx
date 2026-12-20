import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import API from "../api";
import { byModelOrder, formatMetric } from "../format";

function Section({ title, children }) {
  return (
    <section className="card">
      <h2 className="mb-3 text-xl font-semibold">{title}</h2>
      <div className="space-y-3 leading-relaxed">{children}</div>
    </section>
  );
}

const n = (value) => (typeof value === "number" ? value.toLocaleString() : "…");

function About() {
  const [info, setInfo] = useState(null);

  useEffect(() => {
    API.get("/models")
      .then((response) => setInfo(response.data))
      .catch((error) => console.error(error));
  }, []);

  const dataset = info?.dataset ?? {};
  const isot = dataset.isot ?? {};
  const external = dataset.external;
  const trained = (info?.models ?? []).filter((m) => m.metrics);
  const sample = trained[0]?.metrics;
  const cross = info?.cross_dataset;
  const crossRows = cross
    ? Object.entries(cross.models).sort(byModelOrder(([key]) => key)).map(([, m]) => m)
    : [];
  const pct = (v) => `${(v * 100).toFixed(1)}%`;

  return (
    <div className="page max-w-4xl">
      <h1 className="page-title">About & methodology</h1>
      <p className="page-subtitle">
        How the detector was built and evaluated, and what its results can
        and cannot tell you.
      </p>

      <div className="space-y-6">
        <Section title="What this tool does">
          <p>
            The detector classifies an English news article as <strong>FAKE</strong> or{" "}
            <strong>REAL</strong> using machine-learning models: four classical models
            trained on word statistics and, where they are installed, two neural
            networks, a BiLSTM and a fine-tuned DistilBERT language model. It estimates
            whether an article&apos;s{" "}
            <em>writing</em> resembles the fake or the real articles it was trained
            on.
          </p>
          <p>
            The labels come from the <em>publisher</em>, not from checking each article:
            in the main dataset every REAL article is from the Reuters news agency and
            every FAKE one from a site flagged as unreliable. So the models learn what
            these publishers&apos; articles look like, and their accuracy measures how
            well they recognise that style, not how well they recognise false claims.
            Articles from other sources score much lower (see the cross-dataset
            experiment below).
          </p>
          <p className="notice">
            The style models do <strong>not</strong> check facts, sources or claims. A REAL
            verdict does not mean an article is true, and a FAKE verdict does not mean it is
            false. The optional claim check compares single claims with Wikipedia (see below),
            but it is not a fact-check either. Always verify important claims with reliable
            sources.
          </p>
        </Section>

        <Section title="Datasets">
          <p>
            <strong>ISOT Fake News dataset</strong> (University of Victoria): two CSV
            files of articles, mostly US politics and world news from 2016–2017.{" "}
            <code>True.csv</code> holds articles from the Reuters news agency,{" "}
            <code>Fake.csv</code> articles from websites flagged as unreliable.{" "}
            {n(isot.raw_articles)} articles; after removing {n(isot.empty_dropped)} with
            no text left after cleaning and {n(isot.duplicates_dropped)} duplicates,{" "}
            <strong>{n(isot.unique_articles)}</strong> remain ({n(isot.fake_articles)} fake,{" "}
            {n(isot.real_articles)} real).
          </p>
          {external && (
            <>
              <p>
                <strong>WELFake</strong> (Verma et al., 2021, {external.license}) merges
                Kaggle, McIntire, Reuters and BuzzFeed Political articles. Its Reuters part
                is ISOT, so the {n(external.isot_overlap_removed)} articles whose text or
                title also appears in ISOT are removed; after deduplication{" "}
                <strong>{n(external.unique_articles)}</strong> articles from other sources
                remain ({n(external.fake_articles)} fake, {n(external.real_articles)} real).
              </p>
              <p className="muted">
                Two quirks: WELFake&apos;s documentation states label 0 = fake, but its
                labels are actually 1 = fake (checked against the ~44,000 articles it shares
                with ISOT). And its &quot;real&quot; class includes many Breitbart articles,
                a labelling choice inherited from its source data.
              </p>
            </>
          )}
        </Section>

        <Section title="Text preprocessing">
          <p>The same cleaning runs during training and for every prediction:</p>
          <ol className="list-decimal space-y-1 pl-6">
            <li>
              Remove leading datelines (e.g. &quot;WASHINGTON (Reuters) –&quot;,
              &quot;RIO DE JANEIRO —&quot;) and date stamps, present in many real
              articles.
            </li>
            <li>
              Remove publishing boilerplate that identifies the source rather than the
              story: image credits (&quot;Featured image via … Getty Images&quot;),
              &quot;Via:&quot; / &quot;Read more:&quot; attributions, embedded tweets and
              @handles, &quot;Reporting/Editing by&quot; and &quot;contributed to this
              report&quot; credits, author footers, share buttons and site navigation
              (&quot;Share on Facebook&quot;, &quot;You are here: Home&quot;), and outlet
              names such as &quot;Reuters&quot; and &quot;Breitbart&quot;. Each of these
              occurs almost only in one class.
            </li>
            <li>
              Lowercase, remove URLs, expand negative contractions (&quot;doesn&apos;t&quot;
              → &quot;does not&quot;, also the &quot;doesn t&quot; left where a scraper lost
              the apostrophe, common in the fake articles), replace non-letters, including digits, with spaces.
            </li>
            <li>
              Remove English stopwords (NLTK list), except the negations &quot;not&quot;,
              &quot;no&quot;, &quot;nor&quot; and &quot;never&quot;, so &quot;safe&quot; and
              &quot;not safe&quot; stay different.
            </li>
          </ol>
          <p className="muted">
            Steps 1–2 matter: without them the models can score highly by
            recognising the publisher&apos;s formatting instead of the content. An
            attribution such as &quot;Source: …&quot; is removed only up to the end of the
            source name, so the sentence after it is kept. Numbers are dropped for the
            word-statistics models: they cannot compare values, and years would tell
            them the period of the article. The neural models keep stopwords and word
            order but lowercase the text: DistilBERT also reads numbers and punctuation,
            the BiLSTM drops punctuation and reads every number as the same token.
          </p>
        </Section>

        <Section title="Features and models">
          <p>
            Each article becomes a <strong>TF-IDF</strong> vector: up to 50,000
            single words and two-word phrases that appear in at least 2 training
            articles, with sublinear term frequency. Four classifiers are trained on
            it:
          </p>
          <ul className="list-disc space-y-1 pl-6">
            <li>
              <strong>Logistic Regression</strong>: a linear model that outputs
              probabilities directly.
            </li>
            <li>
              <strong>Linear SVM</strong> (LinearSVC): a linear maximum-margin model.
              It has no probabilities of its own, so it is wrapped in Platt-scaling
              calibration (5-fold <code>CalibratedClassifierCV</code>).
            </li>
            <li>
              <strong>Random Forest</strong>: 300 decision trees; the probability is
              the share of trees voting for each label.
            </li>
            <li>
              <strong>Naive Bayes</strong> (Complement NB): a probabilistic model that
              treats words as independent, a common baseline for text. That assumption
              makes its raw probabilities too extreme, so it is calibrated like the
              SVM.
            </li>
          </ul>
          <p>
            The vectorizer and classifier are saved together as one scikit-learn
            pipeline, so each model always uses exactly the vocabulary it was trained
            with.
          </p>
          <p>
            The <strong>BiLSTM</strong> is a recurrent neural network trained from
            scratch on the same training articles. It reads the first 300 words of an
            article in order, as word vectors it learns during training: one LSTM
            reads the text forwards, another backwards, and their outputs over all
            words are pooled into one score. It knows only the words of its training
            articles, so it sits between the word-count models and DistilBERT, which
            starts from general English.
          </p>
          <p>
            <strong>DistilBERT</strong> is a smaller version of the BERT language
            model, pre-trained on English books and Wikipedia and fine-tuned here for
            two epochs on the same training articles. Instead of word counts it reads
            the words in order, in context, so it keeps punctuation and common words
            (the same source boilerplate is removed). It reads only the first 256
            word pieces, about 200 words, of each article.
          </p>
          <p>
            Both neural models need PyTorch and more computation, so they are
            optional: without them the app runs with the four classical models.
          </p>
        </Section>

        <Section title="Evaluation">
          <p>
            Each dataset is split once ({dataset.test_size ? dataset.test_size * 100 : "…"}%
            test, stratified by label, random seed {dataset.random_state ?? "…"}) and the
            training parts are combined:{" "}
            {sample ? `${n(sample.train_size)} training and ${n(sample.test_size)} test` : "training and test"}{" "}
            articles in total. The vectorizer is fitted on the training part only, and
            every model is scored on the same unseen test articles, both together and
            per dataset. The BiLSTM and DistilBERT use the same split and set aside 10%
            of their training articles to calibrate their probabilities (temperature
            scaling); the BiLSTM also uses them to decide when to stop training.
            FAKE is the positive class:
          </p>
          <ul className="list-disc space-y-1 pl-6">
            <li><strong>Accuracy</strong>: share of test articles labelled correctly.</li>
            <li><strong>Precision</strong>: of the articles labelled FAKE, the share that were fake.</li>
            <li><strong>Recall</strong>: of the fake articles, the share that were caught.</li>
            <li><strong>F1</strong>: harmonic mean of precision and recall.</li>
            <li>
              <strong>ROC-AUC</strong>: how well the FAKE probability ranks fake above
              real articles, across all thresholds (1.0 = perfect).
            </li>
            <li>
              <strong>Brier score</strong>: mean squared difference between the FAKE
              probability and the true label (0 = perfect). Unlike the others it also
              checks whether the confidence shown to users is realistic.
            </li>
          </ul>
          {trained.length > 0 && (
            <p>
              Results:{" "}
              {trained
                .map((m) => `${m.metrics.display_name} F1 ${formatMetric(m.metrics.f1)}`)
                .join(", ")}
              . Full figures and confusion matrices are on the{" "}
              <Link to="/models" className="text-accent hover:underline">
                Model evaluation
              </Link>{" "}
              page.
            </p>
          )}
        </Section>

        {cross && (
          <Section title="Generalisation to other sources">
            <p>
              Because the ISOT test articles come from the same sources as the
              training articles, the scores above say little about unseen sources.
              The models are therefore also tested on{" "}
              {cross.external_dataset.unique_articles.toLocaleString()} articles from
              the WELFake dataset (Verma et al., 2021; Kaggle, McIntire and BuzzFeed
              Political sources) after removing every article that also appears in
              ISOT. Three training setups are compared, each scored on both held-out
              test sets:
            </p>
            <div className="overflow-x-auto rounded-lg border border-line">
              <table className="w-full text-sm tabular-nums">
                <thead className="table-head">
                  <tr>
                    <th className="p-2">Model</th>
                    <th className="p-2">Setup</th>
                    <th className="p-2 text-right">Accuracy ISOT</th>
                    <th className="p-2 text-right">Accuracy external</th>
                  </tr>
                </thead>
                <tbody>
                  {crossRows.map((m) =>
                    Object.entries(m.setups).map(([setup, r], i) => (
                      <tr key={`${m.display_name}-${setup}`} className="border-t border-line">
                        <td className="p-2">{i === 0 ? m.display_name : ""}</td>
                        <td className="p-2">{cross.setups[setup]}</td>
                        <td className="p-2 text-right">{pct(r.test.isot.accuracy)}</td>
                        <td className="p-2 text-right">{pct(r.test.external.accuracy)}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
            <p>
              Trained on ISOT only, the TF-IDF models&apos; accuracy on the external
              articles falls to roughly the level of always answering REAL. Most
              real articles from other outlets are labelled FAKE: the models learned
              what Reuters articles look like rather than what makes news reliable.
              DistilBERT, pretrained on general English, makes the opposite
              mistake: it labels most of the external fake articles REAL. That
              gives it a higher accuracy but a lower F1, so it does not
              generalise clearly better. Either way, one dataset is not enough.
              Adding
              external articles to the training data recovers most of the
              external accuracy at a small cost on ISOT, so{" "}
              <strong>the app uses the combined models</strong>. Their external test
              articles still come from the same outlets as their external training
              articles; sources absent from both datasets would again be harder.
            </p>
          </Section>
        )}

        <Section title="Explanations">
          <p>
            For the linear models, each word in the article contributes its TF-IDF
            weight times the model&apos;s coefficient for that word. Positive
            contributions push towards FAKE, negative ones towards REAL. For the
            calibrated SVM the coefficients of its five internal models are averaged.
            Naive Bayes is linear in the same way: a word&apos;s weight is the
            difference between its FAKE and REAL log weights, also averaged over the
            five calibration folds.
            The Random Forest has no per-word direction, so it lists the words with
            the highest TF-IDF weight times feature importance.
          </p>
          <p>
            The BiLSTM and DistilBERT have no fixed weight per word, because a
            word&apos;s effect depends on its context. Their explanations use{" "}
            <em>gradient × input</em>: how much the FAKE-versus-REAL score would
            change with each word, summed over the word&apos;s occurrences (and, for
            DistilBERT, its pieces). This is an approximation, unlike the exact
            contributions of the linear models.
          </p>
          <p>
            These are <em>statistical</em> signals: they show which word patterns the
            model associates with each label in this dataset, not why an article is
            true or false.
          </p>
        </Section>

        <Section title="Claim check">
          <p>
            The Claim check page, and the button under a prediction, give a second, separate
            signal. Sentences with a name, a number or a date are treated as claims (for
            &ldquo;X said that Y&rdquo; only Y is checked). For each claim Wikipedia is
            searched, the passages most similar to the claim are kept, and a natural language
            inference model (DeBERTa-v3, trained on MultiNLI, FEVER-NLI and ANLI) judges
            whether a close passage supports or contradicts it. Published fact-checks are
            searched too if the server has a Google Fact Check Tools key. Each claim gets
            SUPPORTED, CONTRADICTED or NOT ENOUGH EVIDENCE with the evidence behind it; there
            is no overall verdict, and the result is never combined with the style score.
          </p>
          <p>
            It runs only when you ask, because it sends search terms from the article to
            Wikipedia. Most claims in news articles get &ldquo;not enough evidence&rdquo;,
            because Wikipedia does not cover recent or local events. The inference model makes
            mistakes: for example, it read a passage about the Eiffel Tower&apos;s planned
            demolition as contradicting the year the tower was completed. Its thresholds were
            chosen on labelled claims from FEVER, a fact-checking dataset built from Wikipedia,
            except that a passage must stay closer to the claim than FEVER alone would suggest,
            so that passages about other subjects do not decide claims Wikipedia does not cover.
            How often its verdicts on news claims are right has not been measured yet.
          </p>
        </Section>

        <Section title="Limitations">
          <ul className="list-disc space-y-2 pl-6">
            <li>
              <strong>Narrow domain and period.</strong> The data is mostly 2016–2017
              US politics. Accuracy on other topics, countries or years is unknown and
              likely much lower.
            </li>
            <li>
              <strong>Style, not truth.</strong> The real and fake articles come from
              different sets of outlets (in ISOT, a single wire service versus partisan
              sites). The models largely learn that difference in writing style (e.g. &quot;said&quot;,
              weekday names vs. informal, opinionated wording), so a true opinion piece
              may be labelled FAKE and a fabricated story written in wire-service style
              may be labelled REAL.
            </li>
            <li>
              <strong>Residual formatting signals.</strong> Some formatting
              differences survive cleaning: for example Reuters writes
              &quot;U.S.&quot; while many fake-news sites write &quot;US&quot;, so the
              token &quot;us&quot; leans towards FAKE.
            </li>
            <li>
              <strong>High test scores overstate real-world performance.</strong> The
              test articles come from the same sources as the training articles; on
              articles from other sources the accuracy is far lower (see
              &quot;Generalisation to other sources&quot; above).
            </li>
            <li>
              <strong>P(unreliable-source style) is a style score.</strong> 95% means the
              wording closely resembles the articles from unreliable sites in the training
              data, not that the article is 95% likely to be false.
            </li>
          </ul>
        </Section>

        <Section title="System">
          <p>
            React + Vite frontend (Tailwind CSS, Recharts) and a FastAPI backend with
            scikit-learn models. Every prediction made on the Analyze and Compare pages
            is stored in PostgreSQL (a comparison as one row per model) and feeds the
            Dashboard, Analytics and History pages. Claim checks are stored in a separate
            table and never count as predictions.
          </p>
        </Section>
      </div>
    </div>
  );
}

export default About;
