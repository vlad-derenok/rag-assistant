import gradio as gr
import requests

API_URL = "http://127.0.0.1:8000/ask"


def answer_question(question: str) -> str:
    if not question.strip():
        return "**Please enter a question.**"

    try:
        response = requests.post(API_URL, json={"question": question}, timeout=120)
        data = response.json()
        return data.get("answer") or data.get("error", "API error")
    except Exception as e:
        return f"**Connection error:** {str(e)}"


def clear_fields():
    return "", "", gr.update(visible=False)


with gr.Blocks(title="BMW RAG Assistant") as demo:
    gr.Markdown(
        """
        # BMW RAG Assistant
        Ask the LLM a question based on BMW documents.
        """
    )

    question_input = gr.Textbox(
        lines=4,
        placeholder="Enter your question...",
        label="Your question"
    )

    with gr.Row():
        submit_btn = gr.Button("Ask", variant="primary")
        clear_btn = gr.Button("Delete", variant="secondary")

    loading = gr.Markdown(
        "**Please wait**",
        visible=False
    )

    answer_output = gr.Markdown(
        label="Model response"
    )
    submit_btn.click(
        fn=lambda: gr.update(visible=True),
        outputs=loading
    )
    submit_btn.click(
        fn=answer_question,
        inputs=question_input,
        outputs=answer_output
    )
    submit_btn.click(
        fn=lambda: gr.update(visible=False),
        outputs=loading
    )
    clear_btn.click(
        fn=clear_fields,
        outputs=[question_input, answer_output, loading]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
