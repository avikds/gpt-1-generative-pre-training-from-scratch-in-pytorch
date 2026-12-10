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

## Results

```
[1] TinyStories: 8,000 stories for pre-training, 2,000 held out for the labelled tasks.
    BPE: 400 merges learned on the 4,707 words seen at least 3 times in the first 4,000 stories
    (paper: 40,000 merges on BooksCorpus); vocabulary 448 tokens. Pre-training stream 2,477,003 tokens
    for 1,596,323 words (1.55 tokens per word); 'grandmother' -> ['gr', 'an', 'd', 'mo', 'ther</w>']
    labelled tasks built from held-out stories, labels known by construction: acceptability 2,976, order 2,973, same_sentence 2,987, cloze 638, sentiment 120
    the first 500 examples of a task train, the last 400 test; classes are balanced (chance 0.50).

[2] GPT1 with 4 post-norm blocks, d = 64, 4 heads, d_ff = 256, 64 learned positions and a tied output layer:
    232,704 parameters (paper: 12 blocks, d = 768, 12 heads, d_ff = 3072, 512 positions). N(0, 0.02^2) init, GELU, dropout 0.1, weight decay 0.01 on weights only, as in the paper.
    Changed: 600 updates of 32 x 64 tokens, peak lr 2e-3, warm-up 60, cosine to 0 (paper: 100 epochs of
    64 x 512 tokens, peak 2.5e-4, warm-up 2,000, cosine to 0).
    zero-shot heuristics during pre-training (200 test examples each, language model only, chance 0.50):
      update  train loss  held-out loss (perplexity)  cloze, RACE rule  acceptability, CoLA rule  sentiment, SST-2 rule
           0       6.105          6.115 ( 452.7)             0.520                     0.450      0.442 (says sad 0.16)
         200       4.040          3.918 (  50.3)             0.675                     0.820      0.500 (says sad 0.00)
         400       3.699          3.577 (  35.7)             0.695                     0.850      0.500 (says sad 0.00)
         600       3.625          3.511 (  33.5)             0.700                     0.860      0.500 (says sad 0.00)
    (update 0 train loss: log V, a uniform guess.) Paper: token-level perplexity 18.4 on BooksCorpus with its own
    tokens (not comparable with ours); its heuristics rise steadily over pre-training (normalized curves only).

[3] Fine-tuning, 500 labels per task: batch 32, 3 epochs, linear decay, 0.2% warm-up, classifier dropout 0.1,
    lambda 0.5 as in the paper; changed: lr 1e-3 (paper: 6.25e-5). Test accuracy on 400 examples (chance 0.50):
                                acceptability          order  same_sentence          cloze    average
      no pre-training                   0.480          0.502          0.472          0.527    0.496
      pre-trained, no aux LM            0.902          0.963          0.475          0.625    0.741
      pre-trained, aux LM               0.748          0.963          0.475          0.593    0.694
      zero-shot (no labels)             0.860              -              -          0.700    (200 test examples)
    ours: pre-training adds 19.9 points to the average; the auxiliary loss changes it by -4.7.
    on same_sentence and cloze no variant gets far above chance from 500 labels and 3 epochs; the zero-shot cloze rule (0.700) beats fine-tuning (0.593).
    paper (average score of its ablation table): full model (aux LM) 74.7, no pre-training 59.9, no aux LM 75.0, LSTM with aux LM 69.1:
    pre-training adds 14.8; the auxiliary loss helps the larger datasets and not the smaller ones.

[4] Layers transferred: the embeddings and the first k blocks start from pre-training, the rest from scratch;
    fine-tuned on 'order' (entailment, aux LM, 500 labels), tested on 400:
      blocks transferred   none (no pre-training)      0      1      2      3      4
      test accuracy                         0.502  0.487  0.505  0.525  0.790  0.963
    paper (MultiNLI and RACE): transferring the embeddings helps and each block adds more, up to 9% for full
    transfer on MultiNLI.

[done in 119s]
```
