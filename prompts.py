"""Prompts of the LogT data engine (arXiv:2611.19200, Section 3).

Text marked PAPER is the paper's wording (Figures 7 and 8). The paper prints only part of those two
prompts and none of the others. Text marked OURS fills those gaps; do not read it as the paper's.
"""

# OURS: the domain facts every vision prompt needs, because the boards are not everyday photos.
DOMAIN = """## Defect types in this image collection
The images are photos of bare printed circuit boards (PCBs).
- missing hole: a pad whose drilled hole is absent
- mouse bite: a small bite-shaped notch in the edge of a copper trace
- open circuit: a trace that is broken, with a gap
- short: unwanted copper that joins two separate traces
- spur: a small unwanted copper spike sticking out of a trace
- spurious copper: an isolated patch of unwanted copper between traces
"""

# ---- QA generator: PAPER, Figure 7 -------------------------------------------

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

QA_RULES_OURS = """3. **Unambiguous**: the question must have exactly one correct answer. Name the target through visible context (nearby labels, pads, connectors, traces, or where it lies on the board), so that a reader who sees only the plain image can tell which object is meant.
4. **Challenging**: the target is small. Ask about a fine detail that can only be confirmed by looking closely at the target, not about the board as a whole.
5. **No annotations**: never mention boxes, colors of boxes, crops, coordinates or annotations in the question or the answer. Do not give the answer away in the question.
6. **Counting**: ask for a count only when you can see every instance of that object in the full image. With one red box, prefer "perception_single". With two red boxes, ask about the relationship between the two objects ("perception_multi").
7. **Output**: return only JSON: {"valid": true, "type": "...", "question": "...", "answer": "..."} or {"valid": false}. The answer is brief: one word, a number or a short phrase.
"""

QA_EXAMPLES_OURS = """
## Example questions by type
- perception_single: "What type of defect is on the trace just below the P3 label?" Answer: "mouse bite"
- perception_multi: "Is the broken trace near the P1 connector to the left or right of the pad with no drilled hole?" Answer: "left"
- counting: "How many pads in the row under the U2 label have no drilled hole?" Answer: "2"
- ocr: "What label is printed next to the pad that has no drilled hole?" Answer: "R12"
- reasoning: "If the row next to the J4 label should have 8 drilled pads, how many are drilled correctly?" Answer: "7"
"""

# ---- QA quality judge: OURS (criteria named in Section 3.1 and Figure 3) -------

JUDGE_SYSTEM_OURS = """You are a strict quality judge for visual question answering data.

## Input
1. The full image.
2. For each target object: its type from the dataset annotation, a larger crop around it, and a crop of the object itself.
3. One or two candidate question-answer pairs.

## Criteria (a pair is valid only if all of them hold)
1. **Correct answer**: the answer matches what the crops and the full image show.
2. **Clear question**: the description fits exactly one target in the full image. If it could also mean another object, the pair is not valid.
3. **About the target**: the question asks about the target object(s), and the image is needed to answer it.
4. **No leaks**: the question does not mention boxes, crops or annotations, and does not contain its own answer.

## Output
Check each pair on its own. If no pair is valid, select null. If one is valid, select it. If both are valid, select the better one: clearer and more challenging. The order of the pairs means nothing.
Return only JSON: {"valid_pairs": [pair numbers], "selected": 1 or 2 or null, "reason": "one short sentence"}
"""

# ---- Image caption for the chain generator: OURS -------------------------------

CAPTION_OURS = """Describe this image for someone who cannot see it. In 120 to 180 words, cover the overall layout, the main regions and where they lie (top left, center, and so on), printed labels, connectors, rows of pads and dense trace areas. Describe only what you can see. Do not guess about faults. Return only the description."""

# ---- Logic chain generator: OURS (Section 3.2, step format from Figure 8) -------

CHAIN_SYSTEM_OURS = """You plan how a person would look for the answer to a visual question with a zoom-in tool. You cannot see the image. You get the question and a caption of the image.

Write two logic chains:
- "multi_hop": first find the visual anchors that the question or the caption mentions, then narrow down to the target, hop by hop. Objects that are far apart can each be reached from the full image.
- "exhaustive": divide the area to search into several parts (four broad patches at most) and examine them systematically, in a fixed order. You do not know which part holds the target, so list every part.

## Format
1. Each chain is a numbered sequence of steps.
2. Each step is "<short noun phrase> (k)": the object or region to zoom into, and the image_id k to zoom into. Image 0 is the full image. The crop returned by step n is image n, so step n may use any k from 0 to n-1.
3. Use at most 6 steps, and no more than needed. Never include the answer in a step.

## Examples
Question: What color is the backpack worn by the person near the gate?
{"multi_hop": ["Gate (0)", "Person (0)", "Backpack (2)"], "exhaustive": ["Crowd (0)", "Left crowd (1)", "Central crowd (1)", "Right crowd (1)"]}
Question: What type of defect is on the trace below the P3 label?
{"multi_hop": ["P3 label area (0)", "Trace below P3 (1)"], "exhaustive": ["Upper left board (0)", "Upper right board (0)", "Lower left board (0)", "Lower right board (0)"]}

Return only JSON: {"multi_hop": ["...", "..."], "exhaustive": ["...", "..."]}
"""

# ---- Logic chain selector: OURS (Section 3.2) -----------------------------------

SELECT_SYSTEM_OURS = """You choose the search strategy for a visual question. You get the full image, the question and two logic chains. Each step "<noun phrase> (k)" zooms into image k.
- Multi-hop suits questions with clear visual references that lead to the target.
- Exhaustive search suits targets that are difficult to locate, when the question gives no clear visual reference.
Choose the more appropriate chain for this image and question, based on task complexity and tool-call efficiency.
Return only JSON: {"choice": "multi_hop" or "exhaustive", "reason": "one short sentence"}
"""

# ---- Reasoning trace generator: PAPER, Figure 8 -----------------------------------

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
1. Your task is to produce a **complete, step-by-step reasoning trace** that visually derives the answer to a question using only what is visible in the provided image.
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

TRACE_RULES_OURS = """3. **One turn at a time**: each reply is one turn, with either one zoom_in call or the final answer. After a zoom_in call you receive the crop as the next image.
4. **Output**: return only JSON. To zoom: {"reasoning": "...", "zoom_in": {"image_id": k, "bbox": [x0, y0, x1, y1]}}. To finish: {"reasoning": "...", "answer": "..."}.
5. **Boxes**: @@BOX_RULE@@
6. **Locate, then zoom**: find the target of the current step in the named image and draw the box around it, with a little margin.
7. **Honest reasoning**: describe only what is visible in the images so far. If a region does not contain the target, say so and move to the next one.
8. **No early answer**: do not state the answer before you have seen the detail that proves it.
9. **Zoom limit**: use at most 6 zoom_in calls.
10. **Style**: write one to three natural sentences per turn, in the first person. The final answer is brief: one word, a number or a short phrase.
"""

TRACE_EXAMPLES_OURS = """
## Example turns (from a different image; the boxes are only examples)
{"reasoning": "I need to find the trace below the P3 label. I can see P3 near the top right of the board, so I will zoom in there first.", "zoom_in": {"image_id": 0, "bbox": @@EX1@@}}
{"reasoning": "I have checked this patch and every trace looks intact, so I will move on to the next part of the board.", "zoom_in": {"image_id": 0, "bbox": @@EX2@@}}
{"reasoning": "In this close-up, a small notch is cut into the edge of the trace.", "answer": "mouse bite"}
"""

# OURS: Section 3.2 gives easy questions a single turn without the tool.
TRACE_DIRECT_OURS = """The target is prominent and the question is straightforward, so there is no logic chain. Answer directly in a single turn without calling zoom_in."""

# Difficulty check (Section 3.2, average@8): the untrained student answers without tools. Wording OURS.
STUDENT_PLAIN_OURS = "Answer the question using a single word, number or short phrase."
