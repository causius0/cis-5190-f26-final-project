"""Andrea's NLP track: pretrained transformer encoders packaged for the leaderboard.

- transformer.py: encoder and WordPiece tokenizer in plain PyTorch; the part
  between the SUBMISSION markers is what gets submitted.
- load_pretrained.py: Hugging Face checkpoints (BERT, DistilBERT, ELECTRA) into that encoder.
- verify.py: both checked against Hugging Face.
- finetune.py: fine-tune on the shared training table, scored on the 2026 validation table.
- export.py: write model.py, preprocess.py and model.pt for the leaderboard.
"""
