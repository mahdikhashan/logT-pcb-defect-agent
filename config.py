"""Shared settings. Set the API key in the environment, not in this file."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
IMG_DIR = os.path.join(DATA_DIR, "images")

# PCB defect dataset: COCO conversion of Huang & Wei (2019), MIT licence
HF_BASE = "https://huggingface.co/datasets/Yeongkwon/pcb-defect-coco/resolve/main"
CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]

SEED = 7
TIERS = ["easy", "medium", "hard"]
TRAIN_PER_TIER = 100          # 3 x 100 = 300 SFT and RL samples
VAL_COUNTS = [34, 33, 33]     # 100 validation samples, one count per tier in TIERS order

MAX_SIDE = 1536               # images are resized to this longest side, for Grok and training
MAX_SEQ = 4096

# xAI (Grok) API, OpenAI-style chat endpoint
XAI_URL = "https://api.x.ai/v1/chat/completions"
XAI_KEY = os.environ.get("XAI_API_KEY", "")
MODEL_CHAIN = os.environ.get("GROK_CHAIN", "grok-4.3")   # text only: reasoning steps
MODEL_TRACE = os.environ.get("GROK_TRACE", "grok-4.6")   # image + text: reasoning trace
MODEL_JUDGE = os.environ.get("GROK_JUDGE", "grok-4.7")   # image + text: quality check

SFT_FILE = os.path.join(DATA_DIR, "sft_train.jsonl")     # also used as the RL prompt set
VAL_FILE = os.path.join(DATA_DIR, "val.jsonl")
