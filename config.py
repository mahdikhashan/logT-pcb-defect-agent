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

# xAI (Grok), OpenAI-style chat endpoint
XAI_URL = "https://api.x.ai/v1/chat/completions"
XAI_KEY = os.environ.get("XAI_API_KEY", "")
MODEL_QA = os.environ.get("GROK_QA", "grok-4.5")           # image: QA generator (paper Figure 7)
MODEL_CHAIN = os.environ.get("GROK_CHAIN", "grok-4.3")     # text: multi-hop and exhaustive chains
MODEL_SELECT = os.environ.get("GROK_SELECT", "grok-4.3")   # text: picks one chain
MODEL_TRACE = os.environ.get("GROK_TRACE", "grok-4.6")     # image: zoom trace, turn by turn
MODEL_JUDGE = os.environ.get("GROK_JUDGE", "grok-4.7")     # image: checks the finished trace
WORKERS = 4                     # parallel calls per tier; 3 tiers x 4 shards = 48 in flight

ATTEMPTS = 3                    # tries per image; a retry is told why the last trace was rejected

SFT_FILE = os.path.join(DATA_DIR, "sft_train.jsonl")       # also the RL prompt set
VAL_FILE = os.path.join(DATA_DIR, "val.jsonl")
