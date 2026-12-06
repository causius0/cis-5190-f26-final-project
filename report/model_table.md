# Every model's metrics

Written by `analysis/model_comparison.py` from `results/models.jsonl`, `results/finetune.jsonl` and the saved validation probabilities (`results/val_probs/`); do not edit by hand. Accuracy is on the 2026 validation links, which no model trained on. Per-outlet recalls come from the saved probabilities and are left out (—) where there are none.

## 1. Every model scored through the official evaluator

| # | Model | Kind | By | Accuracy | Fox recall | NBC recall | ms per link | Parameters | Validation links |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Course baseline | course baseline | the course | 0.7234 | — | — | 0.008 | 6.4M | 72,422 |
| 2 | BERT-base | fine-tuned transformer | Andrea | 0.9172 | 0.927 | 0.904 | 2.88 | 109M | 72,422 |
| 3 | ELECTRA-small | fine-tuned transformer | Andrea | 0.9111 | 0.918 | 0.901 | 0.553 | 13.5M | 72,422 |
| 4 | DistilBERT | fine-tuned transformer | Andrea | 0.9131 | 0.925 | 0.897 | 1.46 | 66.4M | 72,422 |
| 5 | ELECTRA-small + decision heads | fine-tuned, Jev-style heads | Andrea | 0.9071 | 0.916 | 0.895 | 0.827 | 13.7M | 72,422 |
| 6 | Ensemble (2-epoch members) | ensemble | Andrea | 0.9199 | 0.929 | 0.908 | 4.68 | 189M | 72,422 |
| 7 | ELECTRA-small, 3 epochs | fine-tuned transformer | Andrea | 0.9143 | 0.910 | 0.920 | 0.527 | 13.5M | 72,422 |
| 8 | BERT-base, 3 epochs | fine-tuned transformer | Andrea | 0.9150 | 0.916 | 0.914 | 2.75 | 109M | 72,422 |
| 9 | DistilBERT, 3 epochs | fine-tuned transformer | Andrea | 0.9133 | 0.917 | 0.908 | 1.4 | 66.4M | 72,422 |
| 10 | ELECTRA-small + decision heads, 3 epochs | fine-tuned, Jev-style heads | Andrea | 0.9097 | 0.929 | 0.884 | 0.818 | 13.7M | 72,422 |
| 11 | Ensemble: BERT-base + ELECTRA-small | ensemble | Andrea | 0.9222 | 0.925 | 0.918 | 3.3 | 122M | 72,422 |
| 12 | TextCNN (from scratch) | no pretrained weights | Andrea | 0.8700 | 0.906 | 0.824 | 0.564 | 4.1M | 72,422 |
| 13 | Small transformer (from scratch) | no pretrained weights | Andrea | 0.8777 | 0.882 | 0.871 | 0.2 | 11.0M | 72,422 |
| 14 | ELECTRA-small, lr 1e-4 | fine-tuned transformer, one setting changed | Andrea | 0.9106 | 0.916 | 0.903 | 0.527 | 13.5M | 72,422 |
| 15 | ELECTRA-small, lr 2e-4 | fine-tuned transformer, one setting changed | Andrea | 0.9091 | 0.918 | 0.897 | 0.529 | 13.5M | 72,422 |
| 16 | ELECTRA-small, lr 3e-4 | fine-tuned transformer, one setting changed | Andrea | 0.9053 | 0.913 | 0.895 | 0.53 | 13.5M | 72,422 |
| 17 | BERT-base, seed 43 | fine-tuned transformer, one setting changed | Andrea | 0.9139 | 0.914 | 0.914 | 2.75 | 109M | 72,422 |
| 18 | BERT-base, lr 2e-5 | fine-tuned transformer, one setting changed | Andrea | 0.9152 | 0.927 | 0.899 | 2.75 | 109M | 72,422 |
| 19 | BERT-base, lr 5e-5 | fine-tuned transformer, one setting changed | Andrea | 0.9150 | 0.924 | 0.903 | 2.75 | 109M | 72,422 |
| 20 | BERT-base, weight decay 0.1 | fine-tuned transformer, one setting changed | Andrea | 0.9160 | 0.925 | 0.904 | 2.74 | 109M | 72,422 |
| 21 | BERT-base, weight decay 0 | fine-tuned transformer, one setting changed | Andrea | 0.9169 | 0.927 | 0.904 | 2.75 | 109M | 72,422 |
| 22 | BERT-base, no warm-up | fine-tuned transformer, one setting changed | Andrea | 0.9135 | 0.924 | 0.900 | 2.75 | 109M | 72,422 |
| 23 | BERT-base, batch 32 | fine-tuned transformer, one setting changed | Andrea | 0.9156 | 0.929 | 0.897 | 2.74 | 109M | 72,422 |
| 24 | BERT-base + decision heads | fine-tuned, Jev-style heads | Andrea | 0.9130 | 0.913 | 0.913 | 5.31 | 111M | 72,422 |
| 25 | MLP (from scratch) | no pretrained weights | Nelson | 0.8456 | — | — | 0.054 | 3.9M | 72,391 (†) |
| 26 | MLP + bigrams (from scratch) | no pretrained weights | Nelson | 0.8440 | — | — | 0.056 | 20.7M | 72,391 (†) |
| 27 | BiLSTM (from scratch) | no pretrained weights | Nelson | 0.8864 | — | — | 0.144 | 4.2M | 72,391 (†) |
| 28 | BiGRU (from scratch) | no pretrained weights | Nelson | 0.8853 | — | — | 0.115 | 4.1M | 72,391 (†) |
| 29 | MLP, BERT embeddings | pretrained word vectors only | Nelson | 0.8465 | — | — | 0.056 | 23.6M | 72,391 (†) |
| 30 | BiGRU, BERT embeddings | pretrained word vectors only | Nelson | 0.8910 | — | — | 0.129 | 24.1M | 72,391 (†) |

† Scored on the validation table rebuilt on Dec 5 from the scraper's output: 72,391 links against 72,422 in the Dec 4 build; the course baseline scores 0.7234 on both (README, "MLP and recurrent networks").

## 2. Classical models and frozen-vector probes (validation only, not exported)

One row per configuration, at the regularization strength that scored best.

| Features | Reduction | Classifier | C | Accuracy | Fox recall | NBC recall | Variance kept | By |
|---|---|---|---|---|---|---|---|---|
| TF-IDF | none | logistic regression | 10 | 0.8465 | 0.904 | 0.770 | — | Andrea |
| TF-IDF (Siri's settings) | none | logistic regression | 10 | 0.8416 | 0.918 | 0.740 | — | Siri |
| BERT frozen | none | logistic regression | 0.01 | 0.8370 | 0.863 | 0.803 | — | Andrea |
| BERT frozen | PCA 256 | logistic regression | 0.1 | 0.8268 | 0.855 | 0.788 | 90.2% | Andrea |
| TF-IDF | none | perceptron | — | 0.8131 | 0.874 | 0.732 | — | Andrea |
| BERT frozen | PCA 128 | logistic regression | 0.1 | 0.8084 | 0.844 | 0.760 | 79.0% | Andrea |
| TF-IDF | SVD 512 | logistic regression | 0.1 | 0.7989 | 0.837 | 0.748 | 13.6% | Andrea |
| BERT frozen | PCA 64 | logistic regression | 0.1 | 0.7961 | 0.833 | 0.747 | 64.8% | Andrea |
| TF-IDF | SVD 256 | logistic regression | 0.1 | 0.7829 | 0.825 | 0.727 | 9.1% | Andrea |
| TF-IDF (Siri's settings) | SVD 200 | logistic regression | 1 | 0.7733 | 0.943 | 0.546 | 8.9% | Siri |
| TF-IDF | SVD 128 | logistic regression | 0.1 | 0.7715 | 0.826 | 0.698 | 5.9% | Andrea |
| TF-IDF (Siri's settings) | SVD 100 | logistic regression | 1 | 0.7632 | 0.951 | 0.511 | 5.7% | Siri |
| TF-IDF | SVD 64 | logistic regression | 1 | 0.7620 | 0.821 | 0.683 | 3.7% | Andrea |
| TF-IDF (Siri's settings) | SVD 50 | logistic regression | 1 | 0.7445 | 0.959 | 0.456 | 3.6% | Siri |
| BERT frozen | PCA 256 | perceptron | — | 0.7295 | 0.759 | 0.690 | 90.2% | Andrea |
| TF-IDF (Siri's settings) | SVD 25 | logistic regression | 1 | 0.7264 | 0.963 | 0.410 | 2.3% | Siri |
| TF-IDF (Siri's settings) | SVD 10 | logistic regression | 1 | 0.7137 | 0.969 | 0.371 | 1.2% | Siri |
| BERT frozen | PCA 128 | perceptron | — | 0.7050 | 0.709 | 0.699 | 79.0% | Andrea |
| TF-IDF | SVD 256 | perceptron | — | 0.6999 | 0.732 | 0.656 | 9.1% | Andrea |
| TF-IDF | SVD 512 | perceptron | — | 0.6949 | 0.711 | 0.674 | 13.6% | Andrea |
| BERT frozen | PCA 64 | perceptron | — | 0.6772 | 0.679 | 0.675 | 64.8% | Andrea |
| TF-IDF | SVD 128 | perceptron | — | 0.6706 | 0.667 | 0.675 | 5.9% | Andrea |
| TF-IDF | SVD 64 | perceptron | — | 0.6272 | 0.557 | 0.721 | 3.7% | Andrea |
| TF-IDF (Siri's settings) | SVD 2 | logistic regression | 1 | 0.5932 | 0.977 | 0.079 | 0.3% | Siri |

Sources: `analysis/pca_classifiers.py` (TF-IDF with and without SVD, frozen BERT-base vectors with and without PCA); `nlp/frozen_embeddings.py` (the frozen BERT-base vectors alone); `analysis/logistic_regression_shared.py` ("Siri's settings": the vectorizer and classifier of `analysis/logistic_regression.py`, on the team's split).

## 3. Every training run, with the searches

Accuracy is the best checkpoint's score on the validation links during training. "Best at" is the training step of that checkpoint, out of the run's total.

| Run | By | Pretrained | Head | Epochs | Best at | Learning rate | Parameters | Accuracy | Training time |
|---|---|---|---|---|---|---|---|---|---|
| bert-base-uncased | Andrea | bert-base-uncased | cls | 2 | 8,000 of 8,272 | 3e-05 | 109M | 0.9172 | 60 min |
| electra-small-discriminator | Andrea | google/electra-small-discriminator | cls | 2 | 8,272 of 8,272 | 5e-05 | 13.5M | 0.9111 | 9 min |
| distilbert-base-uncased | Andrea | distilbert-base-uncased | cls | 2 | 8,000 of 8,272 | 5e-05 | 66.4M | 0.9131 | 30 min |
| electra-small-discriminator-decision | Andrea | google/electra-small-discriminator | decision | 2 | 8,272 of 8,272 | 5e-05 | 13.7M | 0.9071 | 17 min |
| electra-small-3ep | Andrea | google/electra-small-discriminator | cls | 3 | 8,000 of 12,408 | 5e-05 | 13.5M | 0.9143 | 15 min |
| bert-base-3ep | Andrea | bert-base-uncased | cls | 3 | 8,000 of 12,408 | 3e-05 | 109M | 0.9150 | 112 min |
| distilbert-3ep | Andrea | distilbert-base-uncased | cls | 3 | 8,000 of 12,408 | 5e-05 | 66.4M | 0.9133 | 53 min |
| electra-small-decision-3ep | Andrea | google/electra-small-discriminator | decision | 3 | 10,000 of 12,408 | 5e-05 | 13.7M | 0.9097 | 27 min |
| cnn-scratch-lr2e-3 | Andrea | none | cnn | 3 | 12,408 of 12,408 | 0.002 | 4.1M | 0.8711 | 4 min |
| cnn-scratch-lr1e-3 | Andrea | none | cnn | 3 | 12,000 of 12,408 | 0.001 | 4.1M | 0.8717 | 2 min |
| cnn-scratch-lr5e-4 | Andrea | none | cnn | 3 | 12,408 of 12,408 | 0.0005 | 4.1M | 0.8674 | 2 min |
| cnn-scratch | Andrea | none | cnn | 8 | 24,000 of 33,088 | 0.001 | 4.1M | 0.8706 | 4 min |
| transformer-small-scratch-lr1e-3 | Andrea | none | cls | 2 | 8,272 of 8,272 | 0.001 | 11.0M | 0.8466 | 4 min |
| transformer-small-scratch-lr5e-4 | Andrea | none | cls | 2 | 8,272 of 8,272 | 0.0005 | 11.0M | 0.8711 | 4 min |
| transformer-small-scratch-lr2e-4 | Andrea | none | cls | 2 | 8,272 of 8,272 | 0.0002 | 11.0M | 0.8707 | 4 min |
| transformer-small-scratch | Andrea | none | cls | 10 | 34,000 of 41,360 | 0.0005 | 11.0M | 0.8777 | 18 min |
| electra-small-lr1e-4 | Andrea | google/electra-small-discriminator | cls | 2 | 8,272 of 8,272 | 0.0001 | 13.5M | 0.9105 | 8 min |
| electra-small-lr2e-4 | Andrea | google/electra-small-discriminator | cls | 2 | 8,000 of 8,272 | 0.0002 | 13.5M | 0.9091 | 8 min |
| electra-small-lr3e-4 | Andrea | google/electra-small-discriminator | cls | 2 | 8,272 of 8,272 | 0.0003 | 13.5M | 0.9054 | 8 min |
| bert-seed43 | Andrea | bert-base-uncased | cls | 2 | 4,000 of 8,272 | 3e-05 | 109M | 0.9139 | 54 min |
| bert-lr2e-5 | Andrea | bert-base-uncased | cls | 2 | 8,000 of 8,272 | 2e-05 | 109M | 0.9152 | 53 min |
| bert-lr5e-5 | Andrea | bert-base-uncased | cls | 2 | 8,000 of 8,272 | 5e-05 | 109M | 0.9150 | 53 min |
| bert-wd0.1 | Andrea | bert-base-uncased | cls | 2 | 8,000 of 8,272 | 3e-05 | 109M | 0.9160 | 53 min |
| bert-wd0 | Andrea | bert-base-uncased | cls | 2 | 8,000 of 8,272 | 3e-05 | 109M | 0.9168 | 52 min |
| bert-warmup0 | Andrea | bert-base-uncased | cls | 2 | 8,272 of 8,272 | 3e-05 | 109M | 0.9135 | 53 min |
| bert-batch32 | Andrea | bert-base-uncased | cls | 2 | 16,000 of 16,542 | 3e-05 | 109M | 0.9156 | 69 min |
| bert-base-uncased-decision | Andrea | bert-base-uncased | decision | 3 | 8,000 of 12,408 | 3e-05 | 111M | 0.9130 | 230 min |
| mlp-scratch-lr2e-3 | Nelson | none | mlp | 3 | 8,000 of 12,471 | 0.002 | 3.9M | 0.8446 | 5 min |
| bilstm-scratch-lr2e-3 | Nelson | none | rnn | 3 | 8,000 of 12,471 | 0.002 | 4.2M | 0.8875 | 10 min |
| mlp-bigrams-scratch-lr2e-3 | Nelson | none | mlp | 3 | 8,000 of 12,471 | 0.002 | 20.7M | 0.8427 | 11 min |
| bigru-scratch-lr2e-3 | Nelson | none | rnn | 3 | 8,000 of 12,471 | 0.002 | 4.1M | 0.8886 | 10 min |
| mlp-scratch-lr1e-3 | Nelson | none | mlp | 3 | 8,000 of 12,471 | 0.001 | 3.9M | 0.8403 | 5 min |
| bilstm-scratch-lr1e-3 | Nelson | none | rnn | 3 | 12,471 of 12,471 | 0.001 | 4.2M | 0.8857 | 16 min |
| mlp-bigrams-scratch-lr1e-3 | Nelson | none | mlp | 3 | 8,000 of 12,471 | 0.001 | 20.7M | 0.8405 | 15 min |
| mlp-scratch-lr5e-4 | Nelson | none | mlp | 3 | 12,471 of 12,471 | 0.0005 | 3.9M | 0.8333 | 4 min |
| bigru-scratch-lr1e-3 | Nelson | none | rnn | 3 | 12,471 of 12,471 | 0.001 | 4.1M | 0.8854 | 7 min |
| mlp-bigrams-scratch-lr5e-4 | Nelson | none | mlp | 3 | 12,471 of 12,471 | 0.0005 | 20.7M | 0.8332 | 14 min |
| bilstm-scratch-lr5e-4 | Nelson | none | rnn | 3 | 12,471 of 12,471 | 0.0005 | 4.2M | 0.8814 | 12 min |
| mlp-scratch-lr4e-3 | Nelson | none | mlp | 3 | 8,000 of 12,471 | 0.004 | 3.9M | 0.8454 | 4 min |
| bigru-scratch-lr5e-4 | Nelson | none | rnn | 3 | 12,471 of 12,471 | 0.0005 | 4.1M | 0.8821 | 10 min |
| mlp-bigrams-scratch-lr4e-3 | Nelson | none | mlp | 3 | 8,000 of 12,471 | 0.004 | 20.7M | 0.8393 | 11 min |
| bilstm-scratch-lr4e-3 | Nelson | none | rnn | 3 | 8,000 of 12,471 | 0.004 | 4.2M | 0.8878 | 7 min |
| bigru-scratch-lr4e-3 | Nelson | none | rnn | 3 | 12,471 of 12,471 | 0.004 | 4.1M | 0.8857 | 5 min |
| mlp-scratch | Nelson | none | mlp | 8 | 8,000 of 33,256 | 0.004 | 3.9M | 0.8456 | 10 min |
| bilstm-scratch | Nelson | none | rnn | 8 | 8,000 of 33,256 | 0.004 | 4.2M | 0.8864 | 25 min |
| mlp-bigrams-scratch | Nelson | none | mlp | 8 | 8,000 of 33,256 | 0.002 | 20.7M | 0.8440 | 32 min |
| bigru-scratch | Nelson | none | rnn | 8 | 8,000 of 33,256 | 0.002 | 4.1M | 0.8853 | 19 min |
| mlp-bert-emb-lr2e-3 | Nelson | bert-base-uncased word vectors | mlp | 3 | 12,471 of 12,471 | 0.002 | 23.6M | 0.8361 | 14 min |
| mlp-bert-emb-lr1e-3 | Nelson | bert-base-uncased word vectors | mlp | 3 | 8,000 of 12,471 | 0.001 | 23.6M | 0.8310 | 14 min |
| bigru-bert-emb-lr2e-3 | Nelson | bert-base-uncased word vectors | rnn | 3 | 8,000 of 12,471 | 0.002 | 24.1M | 0.8898 | 24 min |
| mlp-bert-emb-lr5e-4 | Nelson | bert-base-uncased word vectors | mlp | 3 | 10,000 of 12,471 | 0.0005 | 23.6M | 0.8311 | 16 min |
| bigru-bert-emb-lr1e-3 | Nelson | bert-base-uncased word vectors | rnn | 3 | 8,000 of 12,471 | 0.001 | 24.1M | 0.8910 | 37 min |
| bigru-bert-emb-lr5e-4 | Nelson | bert-base-uncased word vectors | rnn | 3 | 8,000 of 12,471 | 0.0005 | 24.1M | 0.8921 | 11 min |
| mlp-scratch-768-lr2e-3 | Nelson | none | mlp | 3 | 12,471 of 12,471 | 0.002 | 23.6M | 0.8507 | 13 min |
| bigru-bert-emb-lr2.5e-4 | Nelson | bert-base-uncased word vectors | rnn | 3 | 8,000 of 12,471 | 0.00025 | 24.1M | 0.8912 | 18 min |
| mlp-bert-emb-lr4e-3 | Nelson | bert-base-uncased word vectors | mlp | 3 | 12,471 of 12,471 | 0.004 | 23.6M | 0.8491 | 12 min |
| mlp-bert-emb | Nelson | bert-base-uncased word vectors | mlp | 8 | 16,000 of 33,256 | 0.004 | 23.6M | 0.8465 | 34 min |
| bigru-bert-emb | Nelson | bert-base-uncased word vectors | rnn | 8 | 8,000 of 33,256 | 0.0005 | 24.1M | 0.8910 | 46 min |
