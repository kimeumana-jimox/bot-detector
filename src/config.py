"""Central settings for the bot detector.

Every number an analyst might want to tune lives here, so it is never a
"magic number" buried in the code. Later phases add model thresholds.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
MODELS_DIR = PROJECT_ROOT / "models"

# ------------------------------------------------------ upload safety limits
# A web-log CSV bigger than this is refused before we try to read it, so a
# huge or hostile upload cannot exhaust the laptop's memory.
MAX_UPLOAD_MB = 50
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_ROWS = 500_000            # rows (requests) per file
MAX_COLUMNS = 50              # a real access log has ~10; 1,000 columns is an attack or a mistake
MAX_FIELD_LENGTH = 2048       # longer URLs / user-agents are cut to this many characters

# --------------------------------------------------------- input schema
# Column names are normalised (lower case, spaces -> "_") before checking.
# A file must contain every REQUIRED column, plus ONE of the client columns.
REQUIRED_COLUMNS = ["timestamp", "http_method", "url", "status_code", "user_agent"]
CLIENT_COLUMNS = ["client_ip", "client_id"]      # raw IP (we anonymise it) or an already-anonymous ID
OPTIONAL_COLUMNS = ["session_id", "label", "bot_type"]
# Anything else in the file is dropped: we keep only what detection needs
# (data minimisation).
KNOWN_COLUMNS = REQUIRED_COLUMNS + CLIENT_COLUMNS + OPTIONAL_COLUMNS

ALLOWED_METHODS = {"GET", "POST", "HEAD", "PUT", "DELETE", "PATCH", "OPTIONS"}

# ------------------------------------------------------------ sessions
SESSION_TIMEOUT_MINUTES = 30   # same convention as the AUTh dataset

# ---------------------------------------------------------- privacy
# Optional secret used to turn IP addresses into stable anonymous IDs.
# It is read from an environment variable, never written in the code.
# If it is not set, a random one is made for each run (IDs then differ
# between runs, which is the safest default).
ANONYMISATION_SALT_ENV_VAR = "BOTDETECT_SALT"

# ---------------------------------------------------- reproducibility
RANDOM_SEED = 42

# ------------------------------------------------------ models (Phases 4-5)
# Share of clients held back for the final test. Split is BY CLIENT, so the
# same client never appears in both training and test data.
TEST_SIZE = 0.25
CV_FOLDS = 5                   # folds used to pick the decision threshold

# The bot threshold is chosen on training data (out-of-fold) as the value
# with the best F1 whose false positive rate on humans stays at or below
# this. A wrongly flagged person costs more than a missed bot (D1).
MAX_FALSE_POSITIVE_RATE = 0.02

# Below the bot threshold but at or above this share of it, a session is
# "Suspicious" rather than "Human": the model is unsure, so a person looks.
SUSPICIOUS_FRACTION_OF_THRESHOLD = 0.5

# Isolation Forest is trained on human sessions only, then a session is
# "unusual" when its anomaly score is worse than this share of humans.
ANOMALY_HUMAN_PERCENTILE = 99.0

# Risk levels from the bot probability (and rule hits). Tunable.
HIGH_RISK_PROBABILITY = 0.90

# Rule signals used for explanations and risk, NOT as model features.
FAILED_LOGIN_ALERT = 5         # failed logins in one session
PROBE_PATH_ALERT = 3           # requests for admin panels / secret files

# Files written by train_model.py
MODEL_FILE = MODELS_DIR / "bot_detector.joblib"
MODEL_HASH_FILE = MODELS_DIR / "bot_detector.joblib.sha256"
REPORTS_DIR = PROJECT_ROOT / "reports"
FEEDBACK_FILE = REPORTS_DIR / "analyst_feedback.csv"
