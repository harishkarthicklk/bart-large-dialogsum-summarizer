# BART-Large Dialogue Summarization

A fine-tuned `facebook/bart-large` sequence-to-sequence model that generates concise, abstractive summaries from multi-turn conversations with speaker-aware tokenization (`#Person1#`–`#Person4#`) using Natural Language Processing (NLP).

🌐 **Live Application:** [Try the Summarizer](https://bart-large-dialogsum-summarizer-o2uwqz9wvecbjyvdb9tfzk.streamlit.app/)

🤗 **Hugging Face Model:** [harish2410/bart-large-dialogsum](https://huggingface.co/harish2410/bart-large-dialogsum)

💻 **GitHub Repository:** [bart-large-dialogsum-summarizer1](https://github.com/harishkarthicklk/bart-large-dialogsum-summarizer1)

---

## 1. Project Overview

Long multi-turn conversations across workplaces, customer support, and daily interactions contain important decisions, action items, and context that are time-consuming to read manually. Standard summarization models may strip speaker identifiers or confuse who initiated a request.

This project uses a fine-tuned **BART-Large (Bidirectional and Auto-Regressive Transformers)** model to generate concise, observer-perspective summaries while preserving speaker attribution across participants (`#Person1#`, `#Person2#`, `#Person3#`, `#Person4#`).

The application allows users to paste any multi-turn dialogue and receive a clean, fluent summary through an interactive Streamlit web interface.

## 2. Dataset Description

The model was fine-tuned on the **DialogSum dataset**, a large-scale, real-life scenario dialogue summarization benchmark consisting of 14,460 labeled conversation-summary pairs.

### Dataset Characteristics

| Attribute | Description |
|---|---|
| Total Records | 14,460 |
| Input Feature | `dialogue` – Multi-turn conversation text annotated with speaker tags |
| Target Feature | `summary` – Human-written abstractive summary capturing key events and speaker roles |
| Auxiliary Metadata | `id`, `topic` |
| Dataset | DialogSum |

### Dataset Splitting

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 12,460 | 86.2% |
| Validation | 500 | 3.5% |
| Testing | 1,500 | 10.4% |
| **Total** | **14,460** | **100%** |

## 3. Data Preprocessing & Tokenization

The following preprocessing pipeline was executed before training:

1. Loaded local `train.csv`, `validation.csv`, and `test.csv` splits using Hugging Face Datasets.
2. Sanitized text fields to safely handle null or non-string entries across batches.
3. Registered speaker identifiers (`#Person1#`, `#Person2#`, `#Person3#`, `#Person4#`) as regular vocabulary tokens using `tokenizer.add_tokens(...)`.
4. Resized model token embeddings using `model.resize_token_embeddings(len(tokenizer))` so the model could recognize the newly added speaker tokens.
5. Tokenized dialogues up to a maximum length of 512 tokens.
6. Tokenized target summaries up to a maximum length of 128 tokens without artificial task prefixes.

## 4. Model Development and Fine-Tuning

The pretrained `facebook/bart-large` encoder-decoder architecture was fine-tuned for conditional sequence-to-sequence text generation.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Base Model | `facebook/bart-large` |
| Architecture | BART Encoder-Decoder |
| Parameters | Approximately 406 million |
| Transformer Layers | 24 |
| Tokenizer | `facebook/bart-large` |
| Custom Tokens | 4 speaker tokens |
| Training Epochs | 3 |
| Per-Device Training Batch Size | 4 |
| Gradient Accumulation Steps | 4 |
| Effective Batch Size | 16 |
| Learning Rate | `2e-5` |
| Learning Rate Scheduler | Cosine |
| Warmup Ratio | `0.06` |
| Label Smoothing Factor | `0.1` |
| Weight Decay | `0.01` |
| Mixed Precision | FP16 |

### Inference & Decoding Strategy

The following generation settings were used to produce fluent and non-repetitive summaries:

| Parameter | Value |
|---|---:|
| Beam Search (`num_beams`) | 4 |
| Early Stopping | True |
| No Repeat N-gram Size | 3 |
| Repetition Penalty | 1.2 |
| Minimum Summary Length | 15 |
| Maximum Summary Length | 128 |

## 5. Sample Test Cases

The following examples can be copied directly into the live Streamlit application to test speaker tracking, detail retention, and multi-party summarization.

### Test Case 1: Customer Support & Order Replacement

**Context:** Two-speaker conversation.

**Input Dialogue:**

```text
#Person1#: Hi, I ordered a wireless keyboard from your website last week, and it arrived with a cracked frame.

#Person2#: I'm really sorry about that! Could you share your order number so I can look into it?

#Person1#: Yes, it's order #48291. I'd like a replacement rather than a refund if possible.

#Person2#: Let me check our stock... Good news, we have that exact model available. I've processed a free replacement shipment, and it will arrive within two business days.

#Person1#: Do I need to ship the damaged keyboard back first?

#Person2#: No, we'll include a prepaid return label inside the new box so you can drop it off at your convenience.
```

**Expected Summary Focus:**

`#Person1#` reports receiving a damaged wireless keyboard, and `#Person2#` arranges a free replacement shipment arriving within two business days along with a prepaid return label.

### Test Case 2: Multi-Speaker Trip Rescheduling

**Context:** Three-speaker conversation.

**Input Dialogue:**

```text
#Person1#: Are we still on for the weekend hiking trip at Blue Ridge?

#Person2#: I checked the weather forecast this morning, and heavy rain is expected all Saturday.

#Person3#: If it's pouring, the trails will be way too muddy. Should we push it to next weekend instead?

#Person1#: Next weekend works for me. What about you, #Person2#?

#Person2#: Let me check my calendar... Yes, I'm completely free next Saturday.

#Person3#: Great, I'll cancel our campsite reservation for tomorrow and rebook it for next week.
```

**Expected Summary Focus:**

Because heavy rain is forecast for Saturday, `#Person1#`, `#Person2#`, and `#Person3#` decide to postpone their hiking trip to next weekend, and `#Person3#` agrees to rebook the campsite.

### Test Case 3: Office Policy Announcement

**Context:** Workplace conversation.

**Input Dialogue:**

```text
#Person1#: Attention everyone, starting Monday our office will switch to a hybrid schedule.

#Person2#: Which days will we be required to come into the office?

#Person1#: Tuesdays, Wednesdays, and Thursdays are mandatory in-office days, while Mondays and Fridays are remote.

#Person2#: What if someone has a client meeting on a Friday?

#Person1#: Meeting rooms will remain open all week for anyone who prefers or needs to come in.
```

**Expected Summary Focus:**

`#Person1#` informs `#Person2#` that the office is switching to a hybrid schedule starting Monday, with mandatory in-office attendance from Tuesday to Thursday and optional office access on remote days.

## 6. Model Saving and Deployment

After completing the fine-tuning process, the following deployment steps were performed:

1. Saved the fine-tuned model weights and updated BPE tokenizer files locally, including `added_tokens.json`, `vocab.json`, `merges.txt`, `config.json`, and `model.safetensors`.
2. Uploaded the trained model artifacts to Hugging Face Hub.
3. Built a lightweight inference frontend using Streamlit with `@st.cache_resource` for model caching.
4. Pushed the application source code to GitHub.
5. Deployed the application using Streamlit Community Cloud.

### Deployment Architecture

| Component | Technology |
|---|---|
| Model Training | Google Colab (T4 GPU) |
| Base Model | Hugging Face Transformers (`facebook/bart-large`) |
| Model Hosting | Hugging Face Hub |
| Source Code Hosting | GitHub |
| Frontend | Streamlit |
| Deployment | Streamlit Community Cloud |

## 7. Application

The Streamlit application provides a clean interface where users can:

1. Paste or type a multi-turn conversation using speaker identifiers such as `#Person1#`, `#Person2#`, etc.
2. Click the **Summarize** button.
3. View the generated abstractive summary immediately.

🌐 **Try the Live Application:** [BART-Large Dialogue Summarizer](https://bart-large-dialogsum-summarizer-o2uwqz9wvecbjyvdb9tfzk.streamlit.app/)

## 8. Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face Hub
- BART (`facebook/bart-large`)
- Evaluate
- ROUGE Score
- Streamlit
- Google Colab
- GitHub

## 9. Project Structure

```text
bart-large-dialogsum-summarizer/
│
├── app.py
├── requirements.txt
└── README.md
```

The fine-tuned model weights and custom tokenizer are hosted separately on Hugging Face Hub (`harish2410/bart-large-dialogsum`) and loaded directly by the Streamlit application.

## 10. Future Improvements

- Improve speaker resolution when participants address each other by first name inside dialogue turns.
- Add interactive sidebar controls for adjustable summary length (`max_length`) and beam width (`num_beams`).
- Support transcript file uploads (`.txt`, `.csv`, `.srt`) and batch meeting summarization.
- Explore parameter-efficient fine-tuning techniques such as LoRA.
- Optimize inference using quantization, ONNX, or other efficient deployment techniques.

---

**Developed using BART-Large, Hugging Face Transformers, and Streamlit.**
