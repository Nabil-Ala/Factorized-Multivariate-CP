from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "FMCP_Results"

N_MAX = 10_000
SEEDS = [88, 12, 37, 59, 75, 28, 16, 30, 48, 13, 47, 5, 64, 68, 8, 7, 91, 42, 99, 100]
ALPHAS = [0.10]

EXPERIMENTS = [
    ("mulan", "scpf", (1, 2)),
    ("mulan", "sf2", (1, 2)),
    ("wang", "taxi", (1, 1)),
    ("camehl", "households", (1, 3)),
    ("camehl", "households", (2, 2)), 
    ("cevid", "air", (1, 2, 3)),
    ("cevid", "air", (2, 2, 2)),
    ("feldman", "house", (1, 1)),
    ("cevid", "births1", (1, 1)),
    ("cevid", "births2", (1, 3)),
    ("cevid", "births2", (2, 2)),
    ("mulan", "rf1", (2, 2, 2, 2)),
    ("mulan", "rf2", (2, 2, 2, 2)),
  
]



MODEL_NAME = "drf"

DRF_CONFIG = {
    "sigma": "tune",
    "sigma_grid": np.logspace(-2, 2, 20),
    "criterion": "cart",
    "n_estimators": 1500,
    "min_samples_leaf": 15,
}



MCP_SAMPLES = 200
PCP_SAMPLES = 200
DRCP_VOLUME_SAMPLES = 300
BATCH_SIZE = 32


METHODS = [
    # LOO selection followed by calibration on the second fold.
    "FMCP-Bonferroni",
    "FMCP-Max-Agg",
    "FMCP-Max-Rank",
    # One random partition, calibrated on the full calibration set.
    "FMCP-Random-Bonferroni",
    "Max-rank",
    "M_CP",
    "CHR-residuals",
    "MAHA_full",
    "DRCP",
    "PCP",
    # Fixed partitions, Bonferroni calibration on the full calibration set.
    "FMCP-Hyperrectangle",
    "FMCP-Ellipsoid",
]
