from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = PROJECT_DIR / "models"

RANDOM_SEED = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
HIDDEN_DIMS = (32, 16)
ACTIVATIONS = ("relu", "swish", "tanh")
BATCH_SIZE = 32
MAX_EPOCHS = 200
PATIENCE = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
THRESHOLD_CONFIGS = {
    "zero": ("zero", "zero"),
    "global_mean": ("mean", "mean"),
    "global_median": ("median", "median"),
    "neuron_wise_O_mean": ("neuron_mean", "zero"),
    "neuron_wise_O_median": ("neuron_median", "zero"),
}
THRESHOLD_METHODS = tuple(THRESHOLD_CONFIGS)
MALIGNANT_LABEL = 1  # diagnosis M is encoded as 1
