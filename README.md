# GPT-1: Generative Pre-Training from Scratch in PyTorch

Improving Language Understanding by Generative Pre-Training (Radford, Narasimhan, Salimans and Sutskever, 2018), rebuilt in PyTorch at CPU size on TinyStories. Learn a byte-pair-encoding vocabulary and tokenize the stories. Build the paper's model: a decoder-only transformer of post-norm blocks with masked multi-head self-attention and GELU feed-forward layers, learned position embeddings, and an output layer tied to the token embedding. Pre-train it on the language-modelling objective with Adam, a linear warm-up and a cosine schedule, and decoupled weight decay on every weight that is not a bias or a gain. Then fine-tune it with the paper's task-specific input transformations (start, delimiter and extract tokens; both orders summed for similarity; a softmax across candidates for multiple choice) and the combined objective L3 = L2 + 0.5 L1 on four small tasks whose labels are known by construction. The final script repeats the paper's analysis at small scale: no pre-training against pre-training with and without the auxiliary language-modelling loss, the number of transferred layers, and zero-shot heuristics tracked during pre-training, with the paper's numbers printed next to ours.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** learn_bpe
- [x] **2.** BPETokenizer
- [x] **3.** Block
- [x] **4.** GPT1
- [x] **5.** lm_loss
- [x] **6.** sample_batch
- [x] **7.** param_groups
- [x] **8.** lr_at
- [x] **9.** pretrain
- [x] **10.** build_inputs
- [x] **11.** task_logits
- [x] **12.** fine_tune
- [x] **13.** zero_shot

---

Built on Deep-ML.
