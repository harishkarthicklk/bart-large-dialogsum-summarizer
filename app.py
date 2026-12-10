import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.title("BART DIALOGUE SUMMARIZATION")

MODEL_ID = "harish2410/bart-large-dialogsum"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    return tokenizer, model

tokenizer, model = load_model()

text = st.text_area("Enter your dialogue:", height=220)

if st.button("Summarize"):
    if text.strip():
        inputs = tokenizer(text, max_length=512, truncation=True, return_tensors="pt")
        with torch.no_grad():
            summary_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=128,
                min_length=15,
                num_beams=4,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
                early_stopping=True
            )
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        st.write("Summary:", summary)
    else:
        st.warning("Please enter a dialogue.")