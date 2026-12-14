"""Central configuration for paths, random seed, and feature groups."""

from pathlib import Path

# Project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data and output paths
DATA_PATH = PROJECT_ROOT / "dataset" / "embedded_system_network_security_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Reproducibility & splitting
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Target and dropped columns
TARGET_COL = "label"
DROP_COLS = ["mean_packet_size"]  # Constant 0.0 across all rows

# Feature groups for ColumnTransformer
# src_port ranges from 1038 to 65484, so it must be scaled.
# Continuous [0, 1] features are scaled too so all numeric inputs share the same scale
# for distance/kernel/linear models (SVM, KNN, Logistic Regression).
NUMERIC_COLS = [
    "packet_size",
    "inter_arrival_time",
    "src_port",
    "packet_count_5s",
    "spectral_entropy",
    "frequency_band_energy",
]

# dst_port only has 3 discrete values (53, 80, 443) -> treat as categories, not numbers.
CATEGORICAL_COLS = ["dst_port"]

# Already one-hot encoded boolean columns -> cast True/False to 1/0.
BOOL_COLS = [
    "protocol_type_TCP",
    "protocol_type_UDP",
    "src_ip_192.168.1.2",
    "src_ip_192.168.1.3",
    "dst_ip_192.168.1.5",
    "dst_ip_192.168.1.6",
    "tcp_flags_FIN",
    "tcp_flags_SYN",
    "tcp_flags_SYN-ACK",
]
