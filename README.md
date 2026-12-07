# Ukuri: Fake News & Claim Verification Pipeline

*Ukuri* is Kinyarwanda for "the truth". Paste a social media post, a forwarded
WhatsApp message or a headline. Ukuri finds factual claims inside it and checks
them against its local knowledge base and, when configured, independent web results.

## MVP scope

What the first version does:

1. Accepts free text (up to 4,000 characters).
2. Splits it into sentences and keeps the ones that look like checkable facts
   (opinions, questions and chatter are dropped). When spaCy is installed, its
   sentence boundaries and NER are used; otherwise the existing lightweight
   sentence and entity heuristics remain available.
3. Ranks local knowledge-base matches with BM25 and TF-IDF, plus Sentence-BERT
   when the optional neural dependencies are available, and optionally searches
   the web with Tavily.
4. Runs Natural Language Inference (NLI) against retrieved evidence.
5. Combines results using source reliability weights into a verdict and confidence.
6. Shows evidence links and stores local and web evidence in the database.

News search is available on demand through NewsAPI.org and configured RSS feeds.
Claims can be checked against web evidence returned by Tavily. Still left out:
scheduled background ingestion, image/video claims, user accounts, and multilingual
input (Kinyarwanda, Swahili, French).

Claim selection is still a lightweight check-worthiness heuristic, not a trained
claim-extraction model. spaCy supplies sentence boundaries and entity mentions
when its English model is installed. Common country/organization aliases are
normalized for search expansion, and candidate ranking includes entity/date
overlap; these matching signals do not determine the truth verdict.

## How the pipeline works

```
text -> sentence split -> claim detection -> evidence retrieval -> NLI -> verdict

news query -> NewsAPI/RSS articles -> claim extraction -> Tavily evidence search
            -> NLI -> candidate verdicts with source links
```

| Step | Neural engine | Lite engine |
|------|---------------|-------------|
| Retrieval | BM25 + TF-IDF + `all-MiniLM-L6-v2` rank fusion | BM25 + TF-IDF rank fusion |
| NLI | `cross-encoder/nli-deberta-v3-small` | Keyword overlap + negation and number-mismatch rules |

The app starts in neural mode if the packages are installed and the models can be
downloaded, otherwise it falls back to lite mode and says so in the page footer.
Lite mode is for demos and tests; use neural mode for anything you want to present as results.

**Verdict rule.** For each claim, `supported_score = max(entailment * reliability)` and
`refuted_score = max(contradiction * reliability)` across the retrieved evidence. If
neither reaches 0.5 the claim is "unclear"; otherwise the higher one wins.
Web results use a conservative default reliability weight of 0.6 and are evidence
candidates, not authoritative fact-checks. Review the linked sources.

## Database: step by step (SQLite)

The schema is in `schema.sql` and is created automatically on first start.
To set it up by hand:

1. **Create the database file**
   ```bash
   sqlite3 ukuri.db < schema.sql
   ```
2. **`sources`**: organisations you trust, each with a reliability weight between 0 and 1.
3. **`kb_facts`**: the knowledge base. One short checkable statement per row, linked to a source.
4. **Load the starter data**
   ```bash
   python -c "import db; db.init_db()"
   ```
   This inserts the sources and facts from `seed_data.py`.
5. **Add your own facts**
   ```bash
   python seed_data.py add "WHO" "health" "Your statement here."
   ```
   (The source must already exist in `sources`. Restart the app to reload the knowledge base.)
6. **`submissions`**: every text a user checks, plus which engine handled it.
7. **`claims`**: one row per extracted claim with its check-worthiness score, verdict and confidence.
8. **`claim_evidence`**: one row per (claim, fact) pair with similarity and the three NLI scores,
   so every verdict can be audited.
9. **`web_claim_evidence`**: external search result links, excerpts and NLI scores for claims.
10. **`claim_context_findings`**: published review citations supporting a contextual `MISLEADING` label.
11. **Inspect local-fact results**
   ```sql
   SELECT c.claim_text, c.verdict, c.confidence, f.statement, s.name
   FROM claims c
   JOIN claim_evidence e ON e.claim_id = c.id
   JOIN kb_facts f ON f.id = e.fact_id
   JOIN sources s ON s.id = f.source_id
   ORDER BY c.id DESC LIMIT 10;
   ```

Relationships: `sources 1-N kb_facts`, `submissions 1-N claims`, `claims 1-N claim_evidence N-1 kb_facts`,
and `claims 1-N web_claim_evidence` / `claim_context_findings`.

For production on AWS/Azure, swap SQLite for PostgreSQL (Amazon RDS or Azure Database
for PostgreSQL). The SQL is plain and only needs `AUTOINCREMENT` changed to `SERIAL`
and `INSERT OR IGNORE` changed to `ON CONFLICT DO NOTHING`.

## Run it locally

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
$env:NEWSAPI_API_KEY = "your-newsapi-key"
$env:TAVILY_API_KEY = "your-tavily-key"
$env:GOOGLE_FACT_CHECK_API_KEY = "your-google-api-key"
# Optional: replace the default BBC World RSS feed (comma-separated URLs).
$env:UKURI_RSS_FEEDS = "https://feeds.bbci.co.uk/news/world/rss.xml"
.\.venv\Scripts\python.exe app.py
```

Obtain API keys from NewsAPI.org, Tavily, and Google Fact Check Tools. Keep them
in environment variables; never put them in source files or commit them. RSS
works without an API key. Google Fact Check results are returned as links separate
from primary reporting evidence; only independent reviews explicitly identifying
missing or distorted context can contribute to a `MISLEADING` label.
Open <http://127.0.0.1:5000>, enter a topic under **Search current news**, and
select **Search news**. Ukuri fetches up to five matching articles, extracts up to
three claims per article, then searches Tavily for evidence for each claim.
NewsAPI is skipped when `NEWSAPI_API_KEY` is unset. Without `TAVILY_API_KEY`,
claims are extracted but explicitly marked as unchecked. Search is on demand,
not continuous background ingestion. Provider limits apply.

To run tests, open another PowerShell window in the project folder:

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

For the optional neural engine and spaCy entity recognition, install
`requirements-neural.txt` instead of `requirements.txt`; then install the English
NER model with `python -m spacy download en_core_web_sm`. The first start may
download the retrieval and NLI models. The health endpoint reports
`claim_analysis_engine` as `spacy` or `heuristic`. To explicitly use the lite
retrieval/NLI engine, set `$env:UKURI_LITE = "1"` before starting the app.

**macOS / Linux**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
export NEWSAPI_API_KEY="your-newsapi-key"
export TAVILY_API_KEY="your-tavily-key"
export GOOGLE_FACT_CHECK_API_KEY="your-google-api-key"
# Optional: comma-separated RSS feed URLs.
export UKURI_RSS_FEEDS="https://feeds.bbci.co.uk/news/world/rss.xml"
python app.py
```

Set `UKURI_LITE=1` to force the lite engine. Run tests with `python -m pytest tests`.

## Model experiments (Phase 5)

The experiment utilities are separate from the live verdict path. Logistic
Regression and linear SVM are text benchmarks; Random Forest and XGBoost use
numeric article/evidence metadata; RoBERTa classifies article text; Sentence-BERT
is evaluated for retrieval; DeBERTa is evaluated on premise/hypothesis NLI pairs.
Their scores are task-specific and are not combined into a truth-voting ensemble.

Datasets are not downloaded or bundled. Use locally obtained copies and comply
with their dataset/publisher licenses. The adapters accept FEVER JSONL, LIAR TSV,
and labeled ISOT, FakeNewsNet, or WELFake CSVs. FEVER claim files contain evidence
IDs rather than the evidence text needed for NLI; prepare explicit JSONL pairs with
`premise`, `hypothesis`, and `label` fields for DeBERTa evaluation.

Install the larger optional model suite, then run article classification, for example:

```powershell
python -m pip install -r requirements-models.txt
python model_lab.py --dataset welfake --data "C:\datasets\WELFake_Dataset.csv" `
  --output-dir model-results --models logistic_regression,linear_svm,random_forest,xgboost
```

For a runner smoke test only, the repository includes a 20-row generated fixture:

```powershell
python model_lab.py --dataset welfake `
  --data tests\fixtures\synthetic_smoke_only_welfake_shape.csv `
  --output-dir model-results\synthetic-smoke `
  --models logistic_regression,linear_svm,random_forest
```

This fixture is synthetic, intentionally tiny, and has artificial label cues. Its
scores are not meaningful and must not be reported as model performance.

For the local six-file ISOT/FakeNewsNet-style directory, use the combined UKURI
loader without modifying its original CSV files:

```powershell
python model_lab.py --dataset ukuri --data Dataset `
  --output-dir model-results\ukuri-dataset `
  --models logistic_regression,linear_svm `
  --validation-size 0.15 --test-size 0.15
```

The combined mode adds the filename-derived `FAKE`/`REAL` labels, normalizes
whitespace and UTF-8 replacement artifacts, removes exact duplicate text/label
pairs, excludes titles or URLs that conflict across labels, and writes a processed
copy plus a preprocessing report under the output directory. Missing article
bodies fall back to the title and are marked in `missing_body`. The original
`Dataset` files are not rewritten.

### Local UKURI dataset benchmark

The local combined dataset run used 60,418 prepared examples and a leakage-resistant
15% validation / 15% test holdout with 42,292 training examples. The original
dataset files were preserved.

| Model | Test accuracy | Test macro F1 | Test FAKE F1 | Test REAL F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 92.15% | 91.64% | 89.57% | 93.71% |
| Linear SVM | 92.38% | 91.89% | 89.90% | 93.88% |

Logistic Regression validation/test ECE was 5.53%/5.61% and its Brier score was
0.0619/0.0610. Linear SVM does not expose probabilities, so its calibration was
not fabricated. These are article-text benchmark results, not final Ukuri verdict
predictions, and the subject-heavy source mixture warrants external-domain testing.

For LIAR claim-text benchmarks, use `--dataset liar` and choose only
`logistic_regression`, `linear_svm`, and/or `roberta`. LIAR's six grades map to
`SUPPORTED`, `MISLEADING`, and `REFUTED`; they are not merged with article-level
`FAKE`/`REAL` labels. Grouped splits use supplied event/story IDs when available
and otherwise exact normalized text/title hashes; provide event-family IDs to
reduce near-duplicate leakage further.

Article/claim classification reports include per-class precision, recall and F1,
macro F1, confusion matrices, and Brier/ECE calibration metrics where probabilities
are available. An uncalibrated SVM reports no probability calibration. The
Sentence-BERT helper reports Recall@K/MRR from explicit relevance judgments, and
the DeBERTa helper reports NLI classification metrics. Results and model artifacts
are written to the selected output directory. No benchmark results are claimed
until real dataset files are supplied and evaluated.

## Evidence assessment (Phase 6)

The canonical API field is `verification_label`: `VERIFIED`, `FALSE`,
`MISLEADING`, or `UNVERIFIED`. The older lowercase `verdict` field remains for
compatibility. `VERIFIED`/`FALSE` require either one source rated at least 0.85
reliability with NLI stance at least 0.80, or at least two distinct sources each
rated at least 0.60 with NLI stance at least 0.70. Duplicate URLs from one host
count as one source. These are conservative operational gates, not empirically
calibrated thresholds.

Supporting and contradicting source counts and an `evidence_sufficiency.status`
are returned separately from `model_confidence`; the latter is a reliability-
weighted NLI score, not calibrated truth probability. If credible evidence supports
and contradicts the claim, it is `UNVERIFIED` with `conflicting` sufficiency.
No matching evidence is also `UNVERIFIED`, never `FALSE`.

`MISLEADING` is intentionally stricter: it requires two independent Google Fact
Check review publishers matching the exact claim and explicitly rating it
“misleading,” “out of context,” or as missing/lacking context. Those reviews are
shown separately from NLI evidence. Other mixed or weak evidence remains
`UNVERIFIED`; there is no general-purpose automatic omission detector yet.

The SQLite migration adds `verification_label` and `evidence_sufficiency` without
rebuilding tables or deleting records. Existing lowercase verdicts are mapped to
the corresponding canonical labels; historical evidence sufficiency is marked
`unknown` because it was not assessed using the new criteria. A new
`claim_context_findings` table persists the review citations behind any
`MISLEADING` result.

## Frontend explanations and citations (Phase 7)

The frontend presents canonical four-label verdicts separately from evidence
sufficiency and NLI model confidence. It groups evidence by supporting,
contradicting and neutral NLI stance, and displays source names and clickable
URLs without inferring publication data that the provider did not return.

The result view shows supporting-source count, contradicting-source count,
context-review source count, sufficiency status and a plain-language reason.
Model confidence is explicitly marked as not calibrated. Published fact-check
reviews and source-backed context findings are shown in separate expandable
sections and are never substituted for primary evidence.

## Provider credentials and database status

The app uses the configured backend providers independently:

- `NEWSAPI_API_KEY` enables NewsAPI article search.
- `TAVILY_API_KEY` enables web evidence search and article extraction.
- `GOOGLE_FACT_CHECK_API_KEY` enables links to published fact-check reviews.

Social-network collection is not configured. NewsAPI, Tavily, and Google Fact
Check provide article search, evidence search, and published-review lookup.

The Flask backend uses Supabase/PostgreSQL for knowledge-base facts, submissions,
claims, and evidence by default. It requires the Supabase schema and its RPC
functions to be installed, as well as backend-only credentials. The earlier
X-only Supabase prototype was removed because X collection is not being used.
The migration utility copied and verified 157 rows from SQLite. Keep `ukuri.db`
as a backup; the app does not automatically sync between the databases.

### Supabase setup and operation

1. In Supabase's SQL Editor, run the current `supabase_schema.sql`. It creates
   tables if missing and installs restricted RPC functions; re-running it does
   not delete the migrated records.
2. Set `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, and
   `UKURI_DATABASE_BACKEND=supabase` in the backend `.env` file. The service-role
   key is secret: never put it in Streamlit/frontend code, commit it, or send it
   in chat.
3. Start the Flask API with `python app.py`. At startup it verifies the database
   RPC and loads facts from Supabase. `/api/check` saves each submission and its
   claims/evidence atomically; `/api/history` reads claims and totals from
   Supabase.

For local SQLite development or the test suite, set
`UKURI_DATABASE_BACKEND=sqlite`; tests also select SQLite when `UKURI_DB` is set.
Do not point a production deployment at SQLite as a fallback.

### Streamlit frontend

The Streamlit app is a separate UI client; it calls Flask and never connects to
Supabase or reads the service-role key. Start the Flask backend in one terminal,
then start Streamlit in another:

```powershell
.\.venv\Scripts\python.exe app.py
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The UI defaults to `http://127.0.0.1:5000` for Flask. Set `UKURI_API_URL` in the
Streamlit process environment when Flask is hosted at a different address.
Available views are text verification, news search, and persisted history.

## API

- `POST /api/check` with `{"text": "..."}` returns claims, verdicts and evidence.
  When `TAVILY_API_KEY` is configured, it searches the web for every extracted claim;
  otherwise it checks only local facts and returns a warning. When configured,
  `GOOGLE_FACT_CHECK_API_KEY` adds separate `fact_checks` review references per claim.
  Claims include extracted `entities`; responses report `claim_analysis_engine`.
- `POST /api/news/check` with `{"query": "..."}` searches NewsAPI/RSS and checks
  extracted claims against Tavily evidence.
  Optional `from` and `to` fields accept ISO-8601 dates or datetimes and are
  passed to NewsAPI for historical or bounded searches. Without a date range,
  NewsAPI sorts by relevance rather than simply favoring the newest headlines.
  Provider coverage and historical availability depend on each provider and plan.
  Articles include extracted `entities`, an `event_match` ranking signal, and
  `retrieval_score`.
  Claim responses may also include `fact_checks`, which are publisher review
  references and do not by themselves determine Ukuri's verdict.
- `GET /api/history` returns recent claims and verdict totals.
- `GET /api/health` returns status and the active engine.

## Deploy (the assignment's cloud milestone)

Build the image once, then pick a platform:

```bash
docker build -t ukuri .
docker run -p 8000:8000 -v ukuri-data:/data ukuri
```

**Azure App Service (simplest)**
```bash
az group create -n ukuri-rg -l southafricanorth
az acr create -g ukuri-rg -n <uniqueacrname> --sku Basic
az acr build -r <uniqueacrname> -t ukuri:1 .
az appservice plan create -g ukuri-rg -n ukuri-plan --is-linux --sku B1
az webapp create -g ukuri-rg -p ukuri-plan -n <uniqueappname> \
   -i <uniqueacrname>.azurecr.io/ukuri:1
az webapp config appsettings set -g ukuri-rg -n <uniqueappname> --settings WEBSITES_PORT=8000
```

**AWS (App Runner)**: push the image to Amazon ECR, create an App Runner service from
that image, set the port to 8000. For the neural engine pick at least 4 GB of memory.

Note: container storage is temporary. Mount a volume or move to PostgreSQL if you want
history to survive restarts.
The Docker build excludes local `.env` files and the SQLite database; inject API keys
through the deployment platform's secret/environment-variable settings.

## Limits

- It only knows what is in its knowledge base. "Not enough evidence" is a real answer, not a failure.
- Claim detection is heuristic, so some factual sentences will be missed and some opinions will slip through.
- Lite mode cannot catch wrong-entity claims (e.g. "Paris is the capital of Rwanda" comes back unclear).
- Verdicts are an aid for a human reader, not a final ruling.
