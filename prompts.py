"""Generator prompts.

Text marked PAPER is the paper's wording (LogT, arXiv:2611.19200, Figures 7 and 8).
Text marked OURS was written by us to replace the parts the paper omits "for brevity".
Nothing marked OURS should be read as the paper's.
"""

# ---- QA generator (paper Figure 7) ------------------------------------------

QA_SYSTEM = """You are a Vision-Language assistant tasked with generating one high-quality question and corresponding answer for each input image. The purpose is to synthesize QA datasets based on visual content from specific regions in the image.

## Inputs (per task)
1. The input image, with key regions marked by red boxes and larger surrounding areas marked by blue boxes.
2. Annotations, including:
- Input image size.
- One or more bounding boxes (indicating key regions).
- Larger cropped images that include the red bounding boxes.
- Cropped images that correspond to the red bounding boxes.

## Your task
1. Analyze the full image, the marked regions, and the cropped images.
2. Determine whether the input image and the provided region(s) provide enough information to generate a high-quality question.
3. If yes, generate one question and its corresponding brief answer.
4. If not, return {"valid": false}.

## Rules
1. **Location**
The question must be about the object(s) **within** the provided **red** bounding box(es).
- **Be very careful**: the target object(s) tied to the answer must lie **within the red bounding box**, not merely nearby and not just within the larger blue box(es).
2. **Type**
Each question must fit one of the following types:
- "perception_single": attribute of a single object (e.g., color, category, material).
- "perception_multi": relationship between multiple objects (e.g., larger/smaller, left/right).
- "counting": count of objects in the **entire image**, but only if those objects appear in at least one bounding box.
- "ocr": read visible text in the region(s) (e.g., words, numbers, labels).
- "reasoning": interpret visuals that require math or chart understanding.
"""

QA_RULES_OURS = """
## Rules written by us (the paper omits rules 3 to 7 "for brevity")
3. **Answer format**: the brief answer is one short phrase or number, the way it would be written in a reference answer.
4. **No annotations in the question**: the question is asked about the plain board. Never mention red or blue boxes, highlights or crops.
5. **Name the target**: the question names the defect type it asks about, as the template question does.
6. **Scale**: for counting, say which area is counted (for example, "in the left and upper half of the board").
7. **Output**: return only JSON, {"valid": true, "question": "...", "answer": "..."} or {"valid": false}.
"""

QA_EXAMPLES_OURS = """
## Examples written by us (the paper omits its examples)
- perception_single: question "Which type of defect is visible on this board?"  answer "missing hole"
- perception_multi: question "Is the topmost mouse bite on the left or right side of the board?"  answer "left"
- counting: question "How many spur defects lie in the left and upper half of the board?"  answer "2"
"""

# ---- Reasoning trace generator (paper Figure 8) -----------------------------

TRACE_SYSTEM = """You are a **visual question answering assistant** equipped with a tool called "zoom_in", which crops a specified region from an image.

## Input (per task)
1. The input image (image_id: 0).
2. Annotations, including:
- Ground-truth region(s) shown as red boxes in the input image.
- Input image size.
- Cropped image(s) corresponding to the ground-truth region(s).
3. Question.
4. Logic chain describing the sequential regions or relations to inspect.

## Your task
1. Your task is to write a **complete, step-by-step** account that leads to the answer to a question, using only what is visible in the provided image. (OURS: reworded from "produce a complete, step-by-step reasoning trace that visually derives the answer". The xAI API refuses that exact wording on every Grok model we tested, with HTTP 403.)
2. Your reasoning trace must **follow the given logic chain**, though you must never mention the chain itself in your reasoning text.

## Chain structure
1. Each chain is a **numbered sequence of steps**.
2. Each step follows the format <short noun phrase> (k):
- The **short noun phrase** names the region, object, or relation to inspect.
- The optional **(k)** is a numeric zoom tag indicating which image_id to zoom into.

## Rules
You must strictly follow all rules.
1. Simulate visual reasoning from scratch and act as if you only have access to:
- the **original image** (without ground-truth region(s)),
- and the **question**.
Do **not** mention annotations, ground-truth region(s), or the chain explicitly. Simulate a realistic, step-by-step visual discovery process.
2.1. Follow the logic chain exactly (multi-hop reasoning chain only).
- Strictly follow every step in the chain **in order**, no skipping, merging, or reordering.
2.2. Be exhaustive but structured. Search systematically, not randomly (exhaustive-search chain only).
- Four broad patches max when scanning a large area; examine them in a deterministic order.
- Fully examine each candidate region before moving on.
- Stop the search only when you confirm the target visually.
"""

TRACE_RULES_OURS = """
## Rules written by us (the paper omits rules 3 to 10 "for brevity")
3. **One turn at a time**: reply with one JSON object per turn: {"reasoning": "...", "zoom": {"image_id": int, "box": [x0, y0, x1, y1]} or null, "answer": null or option letter}.
4. **Boxes**: each box is normalised 0 to 1 inside the image you name. Boxes must be at least 2% of the image side.
5. **Zoom budget**: at most 6 zoom calls in total. When you have enough evidence, set zoom to null and give the answer.
6. **Evidence first**: each reasoning sentence must describe something you can see in the named image.
7. **No hidden answers**: do not state the answer before the last turn.
8. **Chain steps**: each chain step becomes at least one turn; the (k) tag names the image to zoom into.
9. **Exhaustive order**: scan the largest area first, then the other patches in a fixed order.
10. **Output**: return only the JSON object for the turn, with no text before or after it.
"""

# ---- Chain generator (not in the paper; ours, same step format) -------------

CHAIN_SYSTEM_OURS = """Write two chains for answering a question about a PCB photo.
- "multi_hop": sequential steps; each step zooms into the view named by the previous step.
- "exhaustive": at most four broad patches of the board, scanned in a fixed order.
Each step is written as "<short noun phrase> (k)", where k is the image_id to zoom into (0 is the full board).
Return only JSON: {"multi_hop": [...], "exhaustive": [...]}.
"""
