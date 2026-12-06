# LLMs from Scratch: CS781 Coursework

Hands-on assignments from CS781 (Large Language Models, IIT Kanpur), going from word embeddings to training, adapting and interpreting transformer language models.

| Folder | Topic |
|---|---|
| `A0_word2vec_mlp` | Word2Vec features + MLP text classifier |
| `A1_cbow_nnlm` | CBOW from scratch (full softmax, negative sampling, hierarchical softmax), neural LM vs n-gram baselines, English and Hindi |
| `A2_rnn_lstm_gru_seq2seq` | RNN/LSTM/GRU from scratch for multi-label emotion classification, English-Hindi seq2seq translation with attention |
| `A3_transformer_lm` | Decoder-only Transformer LMs from scratch: attention variants (MHA/GQA/MQA/MLA), RoPE, optimizers (SGD/RMSProp/AdamW/Muon) |
| `A4_decoding_peft_distillation` | Decoding strategies, prompting, PEFT/LoRA, QLoRA and quantization, knowledge distillation |
| `A5_grokking_alignment_interp` | Grokking, double descent, preference alignment, mechanistic interpretability with TransformerLens |

The capstone (legal language models trained from scratch) lives in its own repo: https://github.com/F1-N1ck/CS781-Legal-Intelligence-System-230697

## Notes
- Notebooks were run on Kaggle GPUs (T4). Install dependencies per notebook; A4 includes a `requirements.txt`.
- Large artifacts (zips, embedding pickles, and the biggest model weights) are not tracked.
- Credentials were removed from all notebooks.
