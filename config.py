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
TIERS = ["easy", "medium", "hard"]
TRAIN_PER_TIER = 100            # 300 SFT and RL samples
VAL_COUNTS = [34, 33, 33]       # 100 validation samples

# Zoom method (paper: Fu et al., LogT, arXiv:2611.19200)
MAX_ZOOMS = 6                   # paper caps zoom calls at 6
IOG_THRESH = 0.8                # a zoom counts as correct when IoG >= 0.8
MIN_ZOOM_SIDE = 0.02            # normalised, smallest allowed zoom box side

GROK_SIDE = 1536                # image size sent to Grok
MODEL_SIDE = 1024               # image size for Qwen training and inference
MAX_SEQ = 8192                  # multi-image conversations need the room

# xAI (Grok), OpenAI-style chat endpoint
XAI_URL = "https://api.x.ai/v1/chat/completions"
XAI_KEY = os.environ.get("XAI_API_KEY", "")
MODEL_CHAIN = os.environ.get("GROK_CHAIN", "grok-4.3")     # text: multi-hop and exhaustive chains
MODEL_SELECT = os.environ.get("GROK_SELECT", "grok-4.5")   # text: picks one chain
MODEL_TRACE = os.environ.get("GROK_TRACE", "grok-4.6")     # image: zoom trace, turn by turn
MODEL_JUDGE = os.environ.get("GROK_JUDGE", "grok-4.7")     # image: checks the finished trace
WORKERS = 6                     # parallel training items

SFT_FILE = os.path.join(DATA_DIR, "sft_train.jsonl")       # also the RL prompt set
VAL_FILE = os.path.join(DATA_DIR, "val.jsonl")
