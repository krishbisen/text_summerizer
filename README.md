# Text Summarizer

A web app that summarizes text with a **T5-small** model fine-tuned on the SAMSum dialogue dataset, served with **FastAPI**.

![Demo](assets/demo.gif)

[Watch the full-quality video](assets/demo.mp4)

## Features

- Paste text and get a summary in the browser
- `POST /summarize/` JSON API
- Uses a CUDA GPU if available, otherwise CPU

## Tech stack

Python, PyTorch, Hugging Face Transformers, FastAPI, HTML/CSS/JavaScript

## Model

| Setting | Value |
|---|---|
| Base model | `t5-small` |
| Dataset | SAMSum (4,000 train / 500 validation samples) |
| Epochs | 6 |
| Batch size | 8 |
| Max input / summary length | 512 / 150 tokens |
| Decoding | Beam search (4 beams) |
| Average training loss | 0.90 |

## Project structure

```
├── app.py                  # FastAPI backend and inference
├── index.html              # Frontend
├── text_summarizer.ipynb   # Data prep and fine-tuning
├── requirements.txt
└── assets/                 # Demo media
```

## Getting started

The trained weights are not included in this repo, so train the model first.

1. Clone and install
   ```bash
   git clone https://github.com/krishbisen/text_summerizer.git
   cd text_summerizer
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Put `samsum-train.csv` and `samsum-validation.csv` (SAMSum dataset) in the project folder.
3. Run all cells in `text_summarizer.ipynb`. This saves the model to `./saved_summary_model`.
4. Start the app
   ```bash
   uvicorn app:app --reload
   ```
5. Open http://127.0.0.1:8000

## API

```bash
curl -X POST http://127.0.0.1:8000/summarize/ \
  -H "Content-Type: application/json" \
  -d '{"dialogue": "Amanda: I baked cookies. Do you want some? Jerry: Sure!"}'
```

Response: `{"summary": "..."}`

## Limitations

- The model is trained on chat dialogues, so results on articles (as in the demo) can be less accurate.
- Output is lowercase because the text is lowercased during preprocessing.
- Input beyond 512 tokens is cut off.

## Future improvements

- Evaluate with ROUGE scores
- Train on the full dataset
- Add an article dataset such as CNN/DailyMail

## Author

**Krish Bisen** · [GitHub](https://github.com/krishbisen) · [LinkedIn](https://www.linkedin.com/in/krish-bisen-60b1213bb/)
