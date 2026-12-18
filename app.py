"""Gradio demo, run on the Mac: paste a board image, ask a question, see every turn.

  make serve        # llama-server in one terminal
  make app          # this app, at http://127.0.0.1:7860

Each model turn appears in the chat. When the model zooms, the crop it looked at is added to
the gallery, and the final answer is shown at the bottom.
"""
import gradio as gr

from inference import ZoomSession

EXAMPLE_Q = ("Is the topmost mouse bite defect on the left or right side of the board?\n"
             "(A) left\n(B) right\n"
             "Answer with the option's letter from the given choices directly.")


def ask(board, question):
    if board is None or not question.strip():
        yield [], [], "Paste a board image and a question."
        return
    history = [{"role": "user", "content": question}]
    crops, answer = [], None
    session = ZoomSession(board, question)
    try:
        for k, turn in enumerate(session.turns(), start=1):
            text = turn["text"].strip()
            if turn["crop"] is not None:
                crops.append((turn["crop"], f"zoom {len(crops) + 1} (turn {k})"))
                text += f"\n\n*Zoom {len(crops)} shown in the gallery.*"
            history.append({"role": "assistant", "content": text})
            answer = turn["answer"] or answer
            yield history, crops, "working..."
    except OSError as e:
        history.append({"role": "assistant", "content": f"Could not reach llama-server: {e}"})
        yield history, crops, "error"
        return
    yield history, crops, f"Answer: {answer}   (zooms used: {len(crops)})"


with gr.Blocks(title="LogT zoom demo") as demo:
    gr.Markdown("## LogT zoom demo\nPaste a PCB board image, write the question with its options, "
                "and press **Ask**. Each turn of the model, and each zoom crop, is shown.")
    with gr.Row():
        with gr.Column(scale=1):
            board = gr.Image(type="pil", label="Board image (paste or upload)", height=420)
            question = gr.Textbox(label="Question with options", value=EXAMPLE_Q, lines=5)
            run = gr.Button("Ask", variant="primary")
        with gr.Column(scale=1):
            chat = gr.Chatbot(label="Turns", height=420)
            gallery = gr.Gallery(label="Zoom crops", columns=3, height=240)
            status = gr.Markdown()
    run.click(ask, inputs=[board, question], outputs=[chat, gallery, status])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=7860)
