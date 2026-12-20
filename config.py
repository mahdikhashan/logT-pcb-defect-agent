"""Shared settings. Put the API key in the environment, never in this file."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
IMG_DIR = os.path.join(DATA_DIR, "images")
CROP_DIR = os.path.join(DATA_DIR, "crops")
RUN_DIR = os.path.join(ROOT, "runs")

# PCB defect dataset: COCO conversion of Huang & Wei (2019), MIT licence, synthetic defects
HF_BASE = "https://huggingface.co/datasets/Yeongkwon/pcb-defect-coco/resolve/main"
CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]

SEED = 7
# Zoom method (paper: Fu et al., LogT, arXiv:2611.19200)
MAX_ZOOMS = 6                   # paper caps zoom calls at 6
IOG_THRESH = 0.8                # a zoom counts as correct when IoG >= 0.8
MIN_ZOOM_SIDE = 0.01            # normalised, smallest allowed zoom box side

MODEL_SIDE = 1024               # image size for Qwen training and inference
MODEL_NAME = os.environ.get("STUDENT", "unsloth/Qwen3.5-4B")
LOAD_4BIT = os.environ.get("LOAD_4BIT", "1") == "1"   # QLoRA, so 4B can fit a 16 GB T4. LOAD_4BIT=0 turns it off.
# Unsloth advises against 4-bit training for Qwen3.5 (larger quantization error than usual).
MAX_SEQ = 8192                  # multi-image conversations need the room

# RL, paper Section 4.2 (off-the-shelf GRPO, multi-turn with zoom crops)
RL_STEPS = 100                  # the paper runs 100
SFT_EPOCHS = 3                  # SFT passes over the traces
SFT_SAVE_STEPS = 25             # SFT checkpoint interval, so a lost session can continue
RL_PROMPTS_PER_STEP = 2         # prompts per step; each gets RL_ROLLOUTS rollouts
RL_ROLLOUTS = 8                 # paper: 8 rollouts per prompt
RL_LR = 1e-6                    # paper: constant 1e-6
RL_CLIP_LOW = 0.2               # standard lower clip
RL_CLIP_HIGH = 0.315            # paper: clip-higher ratio 0.315 (Yu et al., 2025)
RL_TEMP = 1.0                   # sampling temperature for rollouts
RL_MAX_NEW = 400                # max tokens per turn in a rollout
R_CORRECT = 1.0                 # paper: r_correct = 1 when the answer matches
R_FORMAT = 0.5                  # paper: r_format = 0.5 when the format is followed
RL_MIN_ZOOM = 0.5               # RL refuses to start when the SFT model zooms on fewer prompts
RL_SAVE_EVERY = 10              # save the adapter every N steps (Colab can disconnect)

# Data engine (paper Section 3). One model plays the QA generator (paper: Qwen2.5-VL-72B), the QA judge,
# chain selector and trace generator (paper: a 106B VLM) and the chain generator (paper: GPT-OSS-120B).
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
TOKEN_FILE = os.path.join(ROOT, ".TOKEN")   # ignored by git
RPM = 40                        # account limit, shared by all threads and processes
THREADS = 24                    # boards in progress at once in one process
THINKING = True                 # the model reasons before it replies; the reasoning is not stored
API_SIDE = 2048                 # longest image side sent to the API
API_MAX_TOKENS = 8000
API_TRIES = 12                  # tries per request during rate limits and outages
FORMAT_TRIES = 3                # tries for a reply in the right format
BOX_UNITS = "pixel"             # what the trace generator writes: "pixel" as in the paper, or "1000"

BOARDS_FILE = os.path.join(ROOT, "tiny_boards.txt")     # the 100 boards of the tiny dataset
MAX_BOX_AREA = 0.01             # paper: boxes above 1% of the image are dropped
PAIR_SHARE = 0.5                # share of two-object questions (the paper gives no number)
CONTEXT_SCALE = 5               # contextual crop: "several times larger" than the box
MAX_DRAWS = 6                   # new random objects for a board when its candidates are rejected

# Difficulty check: average@8 of the untrained student without tools, at temperature 0.8
EASY_SAMPLES = 8
STUDENT_GGUF = "unsloth/Qwen3.5-4B-GGUF:Q4_K_M"
STUDENT_URL = "http://127.0.0.1:8089"

SFT_FILE = os.path.join(DATA_DIR, "sft_train.jsonl")       # also the RL prompt set
VAL_FILE = os.path.join(DATA_DIR, "val.jsonl")
VAL_URL = "https://huggingface.co/datasets/nanoman1/pcb-logt-tiny-data/resolve/main/data/val.jsonl"
