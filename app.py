import gradio as gr

iface = gr.Interface(
    fn=summarize,
    inputs=gr.Textbox(lines=12, placeholder="Paste long text here..."),
    outputs=gr.Textbox(label="Summary"),
    title="Text Summarization (T5 + Gradio)",
    description="Enter long text and get an abstractive summary."
)

iface.launch(share=True)
