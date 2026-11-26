# ML Web Bot Detector: Phase 1 (dataset, architecture, setup)

Status: Phase 1 delivered 25 November 2026. Waiting for kimeu to run the setup commands and confirm before Phase 2.

---

## 1. What, why, when, how (rule 1)

**What are we building?** A detection and analysis tool, not a blocker. It reads web server traffic, groups requests into sessions, measures how each session *behaves*, and labels it Human, Bot or Suspicious, with a risk level (Low, Medium, High) and plain-English reasons an analyst can check.

**Why does it add real value?** Automated traffic is a large share of web traffic, and the harmful part (credential stuffing, scraping, vulnerability scanning, inventory hoarding) increasingly hides behind normal browser user-agents. A rule like "block anything that says `python-requests`" catches only the lazy bots. Behaviour is harder to fake: how fast a client clicks, how regular its timing is, how many logins fail, how many 404s it collects. This project shows that difference with evidence, and it mirrors real SOC work: triage a queue of alerts, tune thresholds, and keep false positives low so analysts trust the tool.

**Who is it for?** Two audiences. (1) A SOC analyst or small-site owner who wants a second opinion on their access logs. (2) A hiring manager reading kimeu's portfolio, who should see detection engineering thinking: data honesty, leakage control, false-positive awareness, and explainable alerts.

**When is it used?** After the fact, on exported logs (batch analysis). It is not inline and does not block in real time. That is deliberate for version 1: a wrong automatic block hurts real users, so a human stays in the loop.

**How?** Logs (CSV) → validate and clean → group into sessions → behavioural features → three models (Logistic Regression baseline, Random Forest primary, Isolation Forest for the unknown) → detection engine (thresholds, risk, reasons) → Streamlit dashboard and CSV export.

**What does success look like?**
- A model whose results are measured honestly on data it never saw, reported with precision, recall, F1, false positive rate and ROC-AUC, not accuracy alone.
- Every alert explains itself ("38 requests/min, timing variance near zero, 12 failed logins").
- An analyst can move a threshold and see the trade-off between catching bots and bothering humans.
- Tests prove the tool rejects malformed or hostile CSV files safely.

---

## 2. Dataset research

I looked for public data that has (a) both human and bot traffic, (b) labels, (c) behavioural detail, and (d) a clear licence.

| Candidate | What it is | Verdict |
|---|---|---|
| **AUTh "Web robot detection – Server logs"** (Lagopoulos & Tsoumakas, Zenodo 3477932, 2019) | Real access logs from the Aristotle University of Thessaloniki library search engine, March 2018. 4.09 million requests, 27,061 IPs, 3,441 user-agents. Comes with a labelled, session-level feature file. | **Recommended as the real-world benchmark.** Real, labelled, permissive licence, small feature file. Label caveats below. |
| Iliou et al., "Detection of advanced web bots by combining web logs with mouse behavioural biometrics" (Zenodo 5549439, 2021) | The Zenodo record holds only the paper PDF, no data files. | Rejected: no downloadable dataset. Good reading for the "advanced bots" section. |
| Lagopoulos et al., "Web robot detection in academic publishing" (arXiv 1711.05098) | Commercial publisher logs, January 2014. 67,484 sessions. | Rejected: the data was not publicly released. Useful for its feature ideas. |
| CIC-IDS2017 / similar IDS sets | Network flows (packets and bytes), not HTTP sessions. | Rejected: wrong level. They describe connections, not browsing behaviour. |
| Generic unlabelled access logs (Kaggle, Hugging Face) | Raw logs with no human/bot label. | Rejected for training: no labels. Some Hugging Face "web server logs" sets are themselves synthetic. |

### The recommended dataset in detail

- **Source:** https://zenodo.org/records/3477932 (DOI 10.5281/zenodo.3477932). Paper: Lagopoulos & Tsoumakas, "Content-aware web robot detection", *Applied Intelligence*, 2020, DOI 10.1007/s10489-020-01754-9.
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0). We may use and redistribute it if we credit the authors. The README will carry the citation.
- **Files:** `simple_features.csv` (15.9 MB, session-level features with labels), `semantic_features.csv` (4.3 MB, topic-model features), `public_v2.json` (3.2 GB raw request logs).
- **Size and balance (from the paper):** 67,352 sessions after removing blank user-agents. 13,494 robots (about 20%) and 53,858 humans (about 80%). That imbalance is realistic and is exactly why accuracy alone would mislead: a model that says "human" every time would score 80%.
- **Sessions:** grouped by IP plus user-agent with a 30-minute idle timeout.
- **Features described in the paper (28 behavioural ones):** session duration, total requests, average and standard deviation of time between requests, % repeated requests, total pages, % GET / POST / HEAD / other, % night-time requests, % images, browsing width and depth, % 2xx / 3xx / 4xx / 5xx responses, % consecutive requests, max request barrage, loop penalty and others. These map well onto what the master prompt asks for (request frequency, interval variance, repetition, error ratio, method distribution).
- **Privacy:** IPs were anonymised by the authors (last 6 digits masked) and the last part of each URL was hashed. Good for us: no personal data enters the project.

### Its limitations, stated honestly

1. **The labels are heuristic, not ground truth.** The authors labelled a session "bot" if its user-agent matched bot lists (Browscap, COUNTER-Robots, Matomo), if it requested `robots.txt`, or if a person judged the user-agent to be a script. Everything else was labelled "human". So a stealthy bot that faked a Chrome user-agent and skipped `robots.txt` is labelled *human*. The authors say labelling "is seldom perfect".
2. **That creates a leakage trap.** If we feed the model user-agent features or "requested robots.txt", it simply re-learns the labelling rules and scores beautifully while learning nothing about behaviour. **Engineering decision:** on this dataset we train on behavioural features only and leave out anything the labeller used. We will also report a test of how well behaviour alone recovers the labels.
3. **One site, one month, 2018.** A university library search engine is not an e-commerce site or a login page. Results will not transfer automatically.
4. **No failed-login field.** It is a search engine with no login flow, so one feature the master prompt asks for does not exist in it.
5. **Not verified by me yet.** The Zenodo host is blocked from my cloud workspace, so I could not open the CSV. The exact column names are confirmed in Phase 2 when you download it. If the columns differ from the paper, I will document it in `docs/ISSUES.md`.

### Recommendation: a two-track data plan

No single public dataset has all the per-request fields the master prompt lists (method, URL, status, failed logins, per-request timestamps) **and** labels. So:

- **Track A, real data (benchmark):** the AUTh `simple_features.csv`. This is where model results that we put in the README come from, clearly labelled as "AUTh 2018, heuristic labels".
- **Track B, synthetic data (pipeline and demo):** a small, documented generator that produces per-request logs with every field in the master prompt, including failed logins. Its job is to exercise the full pipeline (upload → validate → sessionise → features → predict → dashboard) and to feed the tests. It will simulate humans, simple bots (scripted UA, fast and regular), and evasive bots (browser UA, jittered timing, credential stuffing). **Every file, chart and metric from it will be labelled SYNTHETIC**, and its scores will never be presented as real-world performance.

The 3.2 GB raw JSON is optional later work (it would let us re-build sessions ourselves); it is too heavy to make a beginner's first step on a laptop.

---

## 3. Initial architecture

### Data flow

```
traffic CSV ─► data_loader (size limit, safe parse, required columns)
            ─► preprocessing (types, clean, drop bad rows, hash client IDs)
            ─► sessionize (client + 30-min idle timeout)
            ─► feature_engineering (behavioural features per session)
            ─► models: Logistic Regression | Random Forest | Isolation Forest
            ─► detection_engine (thresholds → Human/Bot/Suspicious, risk, reasons)
            ─► dashboard (Streamlit) + CSV export
```

### How the three models fit together

- **Supervised (LR, RF):** learn from labelled examples, "this looked like a bot". Good at known patterns. Logistic Regression is the simple baseline we must beat; Random Forest is the primary model and gives feature importances that help explain alerts.
- **Unsupervised (Isolation Forest):** never sees labels. It learns what normal traffic looks like and flags sessions that are easy to isolate, i.e. unusual. That is how we catch bots that do not resemble anything in the training labels. Its output becomes the **Suspicious** class.
- Final call in the detection engine: high RF bot probability → **Bot**; low probability but high anomaly score → **Suspicious**; otherwise **Human**. Risk levels come from configurable thresholds, never from the probability alone being treated as proof of intent.

### Folder structure (master prompt layout, with four justified additions)

```
ml-web-bot-detector/
├── data/
│   ├── raw/                 # downloaded AUTh files (git-ignored, too big)
│   ├── processed/           # generated features (git-ignored)
│   └── sample/              # small synthetic CSVs committed for demo + tests   [added]
├── docs/                                                                         [added]
│   ├── DECISIONS.md         # every engineering decision and why (rule 2)
│   ├── ISSUES.md            # issues caught and how they were resolved (rule 2)
│   └── DATASET.md           # source, licence, citation, limitations
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py            # thresholds, file-size limit, paths in one place   [added]
│   ├── generate_synthetic_data.py   # Track B generator                        [added]
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── detection_engine.py
│   └── predict.py
├── dashboard/
│   └── app.py
├── models/                  # trained .joblib files (git-ignored) + metrics JSON
├── tests/
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE                  # MIT for the code; dataset keeps its CC BY 4.0
```

Why the additions: `config.py` so thresholds live in one place an analyst can tune instead of being scattered as magic numbers; `generate_synthetic_data.py` because Track B needs a reproducible, reviewable generator rather than a mystery CSV; `data/sample/` so tests and the dashboard work on a fresh clone without a 16 MB download; `docs/` because rule 2 asks for a written trail of decisions and issues.

### Leakage controls planned

- **Grouped split:** all sessions from the same client go to *either* train *or* test, never both (scikit-learn `GroupShuffleSplit`). Otherwise the model memorises a client and the score is inflated. If the AUTh feature file has no client column, we fall back to a stratified split and say so in the results.
- **Time-respecting features:** each session's features use only that session's own requests. Nothing about the future (e.g. "this IP was later banned").
- **No labeller features:** user-agent bot-list matches and `robots.txt` requests are excluded from training on Track A (see limitation 2).
- **Scaling fitted on training data only**, inside a scikit-learn `Pipeline`.

### Phase plan

1. **Phase 1 (this):** dataset choice, architecture, environment setup.
2. **Phase 2:** download AUTh data, inspect columns, write `DATASET.md`; synthetic generator; `data_loader.py` + `preprocessing.py` with security checks; first tests.
3. **Phase 3:** sessionisation + `feature_engineering.py`, with a written reason for each feature; exploratory notebook.
4. **Phase 4:** train LR, RF, Isolation Forest; grouped split; `evaluate_model.py` with full metrics.
5. **Phase 5:** `detection_engine.py` + `predict.py`: thresholds, risk levels, reasons, false-positive review loop.
6. **Phase 6:** Streamlit SOC dashboard.
7. **Phase 7:** full test suite, security hardening review, README with real screenshots and results, GitHub repo + portfolio entry.

---

## 4. Phase 1 setup: exact PowerShell commands

Run these in **Windows PowerShell** (Start menu → type "PowerShell"). Run them one at a time so you can see each result.

### Step 1. Check Python and Git are installed

```powershell
python --version
git --version
```

**Expected:** something like `Python 3.12.7` and `git version 2.47.0.windows.1`. Any Python from **3.10 to 3.13** is fine.

**If it fails:**
- `python` opens the Microsoft Store or says "not recognized": install Python from https://www.python.org/downloads/windows/ and on the first installer screen tick **"Add python.exe to PATH"**. Close and reopen PowerShell.
- `git` not recognized: install from https://git-scm.com/download/win with default options, then reopen PowerShell.

### Step 2. Create the project folder

```powershell
New-Item -ItemType Directory -Path "$HOME\Projects\ml-web-bot-detector" -Force
Set-Location "$HOME\Projects\ml-web-bot-detector"
```

**Expected:** a folder listing line for `ml-web-bot-detector`, then your prompt changes to `PS C:\Users\kimeu\Projects\ml-web-bot-detector>`.

### Step 3. Create the sub-folders

```powershell
$folders = "data\raw","data\processed","data\sample","docs","notebooks","src","dashboard","models","tests"
foreach ($f in $folders) { New-Item -ItemType Directory -Path $f -Force | Out-Null }
New-Item -ItemType File -Path "src\__init__.py","tests\__init__.py" -Force | Out-Null
Get-ChildItem -Recurse -Directory | Select-Object FullName
```

**Expected:** a list of the nine folders (plus `data` itself).

### Step 4. Create the virtual environment

A virtual environment is a private copy of Python for this project, so its libraries don't clash with other projects.

```powershell
python -m venv .venv
```

**Expected:** no output, and a new `.venv` folder appears. Takes 10 to 30 seconds.

### Step 5. Activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

**Expected:** your prompt now starts with `(.venv)`.

**If you see "running scripts is disabled on this system":** Windows blocks scripts by default. Allow them for this PowerShell window only (safest option, nothing permanent changes):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

You will need to run activation (Step 5) every time you open a new PowerShell window for this project.

### Step 6. Confirm the right Python is active and upgrade pip

```powershell
python -c "import sys; print(sys.executable)"
python -m pip install --upgrade pip
```

**Expected:** the first line ends with `ml-web-bot-detector\.venv\Scripts\python.exe`. If it shows a different path, the environment isn't active; repeat Step 5. The second prints `Successfully installed pip-...` (or "Requirement already satisfied").

### Step 7. Start version control

```powershell
git init
git branch -M main
git status
```

**Expected:** `Initialized empty Git repository in ...` and then `On branch main, No commits yet`.

**We install no libraries yet.** `requirements.txt` and the installs come in Phase 2 together with the first code, so every dependency arrives with a reason.

### What to send back

Paste the output of these three lines:

```powershell
python --version
python -c "import sys; print(sys.executable)"
git status
```

If all three look right, say "Phase 1 done" and I'll start Phase 2.

---

## 5. Decisions log (seed for docs/DECISIONS.md)

| # | Decision | Why |
|---|---|---|
| D1 | Detection and analysis only, no automatic blocking | A false positive that blocks a real user is costly; keep a human in the loop. Also required by the brief. |
| D2 | AUTh Zenodo 3477932 as the real-world benchmark | Only public, labelled, licensed (CC BY 4.0), session-level web-robot dataset found; real traffic; already anonymised. |
| D3 | Add a clearly labelled synthetic generator (Track B) | No public dataset has per-request fields + failed logins + labels. Synthetic fills the gap for the pipeline and tests only, never for headline metrics. |
| D4 | Exclude user-agent and robots.txt features when training on AUTh | Those are the rules that created the labels; using them would be label leakage and would hide whether behaviour works. |
| D5 | Grouped train/test split by client | Prevents the same client appearing on both sides and inflating scores. |
| D6 | Report precision, recall, F1, FPR, ROC-AUC, not accuracy alone | 80/20 class imbalance: "always human" already scores 80% accuracy. |
| D7 | Isolation Forest drives a separate "Suspicious" class | Supervised models only know labelled patterns; anomaly detection covers novel behaviour. |
| D8 | Defer the 3.2 GB raw JSON | Too heavy for a first step on a laptop; the 16 MB feature file is enough to start. |
| D9 | `Set-ExecutionPolicy -Scope Process` rather than changing it machine-wide | Least privilege: the change disappears when the window closes. |

## 6. Issues log (seed for docs/ISSUES.md)

| # | Issue caught | Resolution |
|---|---|---|
| I1 | Two different Lagopoulos papers report different session counts (67,484 vs 67,352). | They describe different datasets (2014 commercial publisher, not public, vs 2018 AUTh library, public). We cite only the 2020 paper's AUTh figures. |
| I2 | Iliou et al. Zenodo record looked like a dataset but contains only the paper PDF. | Rejected as a data source; cited as background reading. |
| I3 | AUTh labels come from user-agent rules, so "human" may include stealthy bots. | Documented as a limitation; drives decision D4 and the Isolation Forest role. |
| I4 | Zenodo is unreachable from Claude's cloud workspace, so CSV columns are unverified. | Columns will be checked on kimeu's machine in Phase 2 before any code depends on them. |

## Sources

- AUTh dataset: https://zenodo.org/records/3477932
- Lagopoulos & Tsoumakas 2020, "Content-aware web robot detection": https://intelligence.csd.auth.gr/wp-content/uploads/sites/319/2024/10/lagopoulos-apin-2020.pdf
- Lagopoulos, Tsoumakas & Papadopoulos 2017, "Web robot detection in academic publishing": https://arxiv.org/pdf/1711.05098
- Iliou et al. 2021, "Detection of advanced web bots by combining web logs with mouse behavioural biometrics": https://zenodo.org/records/5549439
