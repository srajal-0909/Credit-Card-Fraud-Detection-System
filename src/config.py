from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SQL_DIR = PROJECT_ROOT / "sql"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DB_PATH = DATA_DIR / "fraud.db"
SCHEMA_SQL = SQL_DIR / "schema.sql"
FEATURE_SQL = SQL_DIR / "feature_query.sql"
EDA_SQL = SQL_DIR / "eda_queries.sql"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Default dataset size when generating local database (~0.8% fraud rate)
DEFAULT_N_CARDHOLDERS = 1200
DEFAULT_N_MERCHANTS = 250
DEFAULT_N_TRANSACTIONS = 60000
