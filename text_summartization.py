
# TEXT SUMMARIZATION USING T5 + GRADIO
# This project loads a pre-trained NLP model (T5)
# and creates an interface for automatic text summarization.

# Install necessary libraries
# (In Google Colab, this will install all required packages)
!pip install transformers gradio sentencepiece torch --quiet


# IMPORTING MODEL + TOKENIZER
# T5ForConditionalGeneration -> the summarization model
# T5Tokenizer -> converts text into tokens for the model
from transformers import T5ForConditionalGeneration, T5Tokenizer

# Load pre-trained model and tokenizer
# t5-small is fast and works well for demo projects
model_name = "t5-small"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)



# SUMMARIZATION FUNCTION
# Takes long text as input
# Adds "summarize:" prefix (required for T5)
# Generates summary using beam search
# Returns clean text summary
import torch

def summarize(text):
    """This function takes long text and returns a short summary."""

    # Remove extra spaces
    text = text.strip()

    # If user enters empty text
    if not text:
        return "Please enter some text."

    # T5 requires a prefix to understand the task
    input_text = "summarize: " + text

    # Tokenize the text (convert to numbers)
    inputs = tokenizer.encode(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True     # Prevent input too long error
    )

    # Generate summary
    summary_ids = model.generate(
        inputs,
        max_length=120,      # Max length of summary
        min_length=25,       # Minimum length of summary
        num_beams=4,         # Beam search (better results)
        length_penalty=2.0,  # Improves quality
        early_stopping=True  # Stop when summary is ready
    )

    # Decode tokens back to readable text
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)
