from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_MANUAL = ROOT / "data" / "manual"
DATA_PROC = ROOT / "data" / "processed"
CONFIG = ROOT / "config" / "team_config.json"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
EVIDENCE = OUT / "acceptance_evidence"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

RAW_LOG = DATA_RAW / "canteen_log_raw.csv"
TRUTH = DATA_RAW / "synthetic_truth.csv"          # evaluation only, never used for training
EVENTS = DATA_MANUAL / "event_calendar.csv"
CORRECTIONS = DATA_MANUAL / "day_corrections.csv"
OVERRIDE_LOG = OUT / "override_log.csv"
EXPERIMENT_LOG = OUT / "experiment_log.jsonl"


def ensure_dirs():
    for p in (DATA_RAW, DATA_MANUAL, DATA_PROC, OUT, FIG, EVIDENCE, MODELS, DOCS):
        p.mkdir(parents=True, exist_ok=True)
