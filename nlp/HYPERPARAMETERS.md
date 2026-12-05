# Hyperparameters and where they come from

How `nlp/finetune.py` is set for the models in `results/`, and what backs each choice. A
setting is one of three kinds: taken from the paper that introduced the model or from established
fine-tuning practice, chosen from our own data, or searched on the 2026 validation set (never on
the leaderboard: see `data_prep/README.md`, "Contamination"). The references are at the end.

Every training run, searches included, is one line of `results/finetune.jsonl`.

## Fine-tuning a pretrained encoder (BERT-base, DistilBERT, ELECTRA-small)

| Setting | Value | Why | Source |
|---|---|---|---|
| Learning rate | 3e-5 for BERT-base (109M parameters), 5e-5 for DistilBERT and ELECTRA-small. Also run: BERT-base at 2e-5 and 5e-5; ELECTRA-small at 1e-4, 2e-4 and 3e-4. | BERT picked the rate on the dev set "among 5e-5, 4e-5, 3e-5, and 2e-5", and RoBERTa searched 1e-5 to 3e-5, so 3e-5 is the middle of the usual range for a base-size encoder. Smaller encoders take more: ELECTRA "found the small models benefit from a larger learning rate" and searched from 1e-4 upward, which is why ELECTRA-small is also run above 5e-5. Too high a rate is the usual cause of unstable fine-tuning. | BERT §4.1, App. A.3; RoBERTa §5.1; ELECTRA App. B; Mosbach et al. §6 |
| Optimizer | AdamW, PyTorch's (Adam with bias correction and decoupled weight decay) | "L2 regularization and weight decay are not identical": decoupled decay regularizes every weight by the same fraction instead of less for weights with a large gradient history. Fine-tuning with the original BERTAdam, which has no bias correction, "observe[s] many degenerate runs" on small datasets. | Loshchilov & Hutter §1–2; Zhang et al. §4; Mosbach et al. §5.1 |
| Weight decay | 0.01 on every parameter. Also run: 0 and 0.1. | BERT uses an "L2 weight decay of 0.01"; RoBERTa 0.1 for GLUE and ELECTRA 0, so the three values cover what the reference recipes use. It is applied to bias and LayerNorm parameters as well; that was not varied. | BERT App. A.2; RoBERTa App. C; ELECTRA Table 7 |
| Learning-rate schedule | Linear warm-up over the first 10% of the steps, then linear decay to 0. Also run: no warm-up. | Warm-up followed by linear decay is BERT's schedule. ELECTRA fine-tunes with a "warmup fraction" of 0.1, RoBERTa with 6% ("linear warmup for the first 6% of steps followed by a linear decay to 0"), and the stability study's baseline uses 10%. Removing warm-up "results in more severe consequences for Transformers than other architectures". | BERT App. A.2; ELECTRA Table 7; RoBERTa §5.1; Mosbach et al. §6; Vaswani et al. §5.3; Liu et al. §5.2 |
| Gradient clipping | Global norm 1.0 | The reference fine-tuning recipe clips the gradient norm at 1.0. | Mosbach et al. §6 |
| Batch size | 64. Also run: 32. | BERT, RoBERTa and ELECTRA fine-tune with 16 to 32 examples per batch. 64 halves the number of steps on the Mac GPU for the same epochs; BERT notes that "large data sets (e.g., 100k+ labeled training examples) were far less sensitive to hyperparameter choice". | BERT §4.1, App. A.3; RoBERTa §5.1; ELECTRA Table 7 |
| Epochs | 2, then 3. The checkpoint with the best validation accuracy is kept (validated every 2,000 steps and at the end). | BERT searched 2, 3 and 4 epochs. Later work calls the three-epoch habit "sub-optimal" and recommends tuning the number of iterations per dataset; the stability study trains to near-zero training loss. All four models peaked at or near the last step after two epochs, so three epochs were run as well. | BERT App. A.3; Zhang et al. §6; Mosbach et al. §6 |
| Dropout | 0.1 | "The dropout probability was always kept at 0.1." | BERT App. A.3 |
| Maximum length | 48 tokens | From our data: headlines have a median of 13 WordPiece tokens and a 99th percentile of 22 (`nlp/verify.py`), so 48 never truncates one. | ours |
| Class weights | Balanced cross-entropy, each outlet weighted by n / (2 n_outlet): 0.80 for Fox and 1.32 for NBC | The training table is 62% Fox, while the provided links are 49/51 and the hidden set is assumed to be about as balanced. A weighted loss is the cost-sensitive counterpart of oversampling, which this study found to be the best method in most cases. | Buda et al. §2.2, §5 |
| Random seed | 42, repeated with 43 for BERT-base | Fine-tuning results vary with the seed; RoBERTa reports medians over five. With 72,422 validation links the binomial standard error at 0.917 is 0.001, so a second seed shows how much of a difference between two runs is noise. | RoBERTa §5.1; Mosbach et al. §4 |

## Models trained from scratch (no pretrained weights)

| Setting | Value | Why | Source |
|---|---|---|---|
| Text CNN shape | Token embeddings of 128; filters 2, 3, 4 and 5 tokens wide with 128 maps each; dropout 0.5 | Kim's sentence CNN uses "filter windows (h) of 3, 4, 5 with 100 feature maps each, dropout rate (p) of 0.5". Width 2 is added because headlines are short (a median of 10 words). | Kim §3.1 |
| Text CNN learning rate | 1e-3. Searched on validation: 2e-3, 1e-3, 5e-4, three epochs each. | Kim trained with Adadelta, mini-batches of 50 and a norm constraint on the weights instead of weight decay, so the rate does not carry over. | Kim §3.1 |
| Small transformer | 4 layers, 256 wide, 4 heads, the same 30,522-token vocabulary as the BERT models, Post-LN as in BERT | About a tenth of BERT-base's parameters, so it trains in under an hour here. Post-LN transformers are "less robust" to train than Pre-LN ones and rely on warm-up; with four layers and the same 10% warm-up that is manageable. | Liu et al. §1, §5.2 |
| Small transformer learning rate | 5e-4. Searched on validation: 1e-3, 5e-4, 2e-4, two epochs each; then 10 epochs at the best. | Training from scratch takes rates far above fine-tuning ones. No paper covers this model on this data, so the rate is searched. | ours |
| Both: tokenizer and vocabulary | BERT's uncased WordPiece tokenizer and vocabulary, nothing pretrained in the weights | Keeps the comparison with the fine-tuned models to one difference, the pretrained weights. | ours |

## What is searched on the validation set

| Model | Varied | Values |
|---|---|---|
| BERT-base | learning rate | 3e-5 (default), 2e-5, 5e-5 |
| BERT-base | weight decay | 0.01 (default), 0, 0.1 |
| BERT-base | warm-up | 10% (default), 0% |
| BERT-base | batch size | 64 (default), 32 |
| BERT-base | seed | 42 (default), 43 |
| BERT-base, DistilBERT, ELECTRA-small, Jev-style head | epochs | 2 (default), 3 |
| ELECTRA-small | learning rate | 5e-5 (default), 1e-4, 2e-4, 3e-4 |
| Text CNN | learning rate | 2e-3, 1e-3, 5e-4 |
| Small transformer | learning rate | 1e-3, 5e-4, 2e-4 |

The model kept for the report and the leaderboard is the one with the highest validation accuracy;
the scores through the official evaluator are in the README's results table.

## References

- Devlin, Chang, Lee, Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language
  Understanding.* [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
- Liu, Ott, Goyal, Du, Joshi, Chen, Levy, Lewis, Zettlemoyer, Stoyanov. *RoBERTa: A Robustly
  Optimized BERT Pretraining Approach.* [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
- Clark, Luong, Le, Manning. *ELECTRA: Pre-training Text Encoders as Discriminators Rather than
  Generators.* [arXiv:2003.10555](https://arxiv.org/abs/2003.10555)
- Sanh, Debut, Chaumond, Wolf. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper
  and lighter.* [arXiv:1910.01108](https://arxiv.org/abs/1910.01108). It reports no fine-tuning
  hyperparameters, so BERT's are used.
- Mosbach, Andriushchenko, Klakow. *On the Stability of Fine-tuning BERT: Misconceptions,
  Explanations, and Strong Baselines.* [arXiv:2006.04884](https://arxiv.org/abs/2006.04884)
- Zhang, Wu, Katiyar, Weinberger, Artzi. *Revisiting Few-sample BERT Fine-tuning.*
  [arXiv:2006.05987](https://arxiv.org/abs/2006.05987)
- Loshchilov, Hutter. *Decoupled Weight Decay Regularization.*
  [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Vaswani et al. *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Kim. *Convolutional Neural Networks for Sentence Classification.*
  [arXiv:1408.5882](https://arxiv.org/abs/1408.5882)
- Buda, Maki, Mazurowski. *A systematic study of the class imbalance problem in convolutional
  neural networks.* [arXiv:1710.05381](https://arxiv.org/abs/1710.05381)
- Liu, Liu, Gao, Chen, Han. *Understanding the Difficulty of Training Transformers.*
  [arXiv:2004.08249](https://arxiv.org/abs/2004.08249)
