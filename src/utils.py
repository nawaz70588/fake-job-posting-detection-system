import os
import urllib.request
import joblib
import logging

# Define project directories relative to this file
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, "notebooks")

DATASET_URL = "https://raw.githubusercontent.com/rohankokkula/Fraudulent-Job-Post-Prediction/master/fake_job_postings.csv"
RAW_CSV_PATH = os.path.join(RAW_DATA_DIR, "fake_job_postings.csv")

# Create all folders if they don't exist
for folder in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR]:
    os.makedirs(folder, exist_ok=True)

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamWriter if hasattr(logging, 'StreamWriter') else logging.StreamHandler()
        ]
    )
    return logging.getLogger("FakeJobDetection")

logger = setup_logging()

def download_dataset(force=False):
    """Download the fake job postings dataset from github mirror if not present."""
    if not os.path.exists(RAW_CSV_PATH) or force:
        logger.info(f"Downloading dataset from {DATASET_URL}...")
        try:
            urllib.request.urlretrieve(DATASET_URL, RAW_CSV_PATH)
            logger.info(f"Dataset downloaded successfully and saved to {RAW_CSV_PATH}")
        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            raise e
    else:
        logger.info(f"Dataset already exists at {RAW_CSV_PATH}")
    return RAW_CSV_PATH

def save_object(obj, filename):
    """Save an object using joblib."""
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(obj, path)
    logger.info(f"Saved object to {path}")

def load_object(filename):
    """Load an object using joblib."""
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    obj = joblib.load(path)
    logger.info(f"Loaded object from {path}")
    return obj
