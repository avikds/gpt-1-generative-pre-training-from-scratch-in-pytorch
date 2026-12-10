"""
GPT-1: Generative Pre-Training from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""GPT-1 from scratch (Radford, Narasimhan, Salimans and Sutskever, 2018, "Improving Language Understanding by
Generative Pre-Training"), at CPU size on TinyStories.

Story: learn a BPE vocabulary and tokenize 8,000 stories; pre-train a small GPT1 (the paper's decoder with post-norm
blocks, learned positions and a tied output layer) for 600 updates on the language-modelling objective, watching the
paper's zero-shot heuristics on held-out stories as it trains; then fine-tune it on four small tasks built from the
held-out stories with the paper's input transformations, and repeat the paper's comparisons: no pre-training,
pre-training without the auxiliary LM loss and with it (lambda 0.5), and the number of transferred blocks. The paper
trains a 12-layer model for 100 epochs on 7,000 books; ours is a few minutes on a CPU, so its numbers are printed next
to ours for direction, not size.
"""
import re
import math
import copy
import time
import random
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


WORD_PATTERN = re.compile(r"[a-z]+|[0-9]|[^\sa-z0-9]")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_words(text):
    """Cut lower-case text into words, digits and single punctuation marks: "lily's cat." -> lily ' s cat ."""
    return WORD_PATTERN.findall(text)


def load_stories():
    """The TinyStories stories in their stored order: lower case, plain ASCII quotes, single spaces."""
    import dml_data
    swap = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2014": "-", "\u2013": "-"}
    stories = []
    for story in dml_data.load("tinystories").stories:
        text = story.lower()
        for a, b in swap.items():
            text = text.replace(a, b)
        stories.append(" ".join(text.encode("ascii", "ignore").decode().split()))
    return stories


def make_tasks(stories, encode, n_ctx=64, seed=0):
    """Labelled tasks built from stories the language model never trains on; every label is known by construction.

    encode(text) -> list of token ids. Every example fits n_ctx tokens once the start, delimiter and extract tokens are
    added. Returns {task: list of examples}:
      "acceptability"  (classification) {"text", "label"}: a real sentence (1) or the same words shuffled (0)
      "order"          (entailment) {"premise", "hypothesis", "label"}: the two halves of one sentence in their
                       order (1) or swapped (0)
      "same_sentence"  (similarity) {"a", "b", "label"}: two fragments from one sentence (1) or from two (0)
      "cloze"          (multiple_choice) {"context", "answers", "label"}: 30 words of a story; the next 4 words and
                       4 words from another story; label = index of the true continuation
      "sentiment"      (zero-shot only) {"text", "label"}: a story up to "... was" just before "very happy" (0) or
                       "very sad" (1), as many of each
    """
    rng = random.Random(seed)
    fits = lambda *parts: sum(len(p) for p in parts) + 3 <= n_ctx
    sentences = [s for st in stories for s in SENTENCE_END.split(st) if len(s.split()) >= 6]
    rng.shuffle(sentences)

    def halves(s):
        w = s.split()
        k = rng.randint(max(2, len(w) // 3), max(2, 2 * len(w) // 3))
        return encode(" ".join(w[:k])), encode(" ".join(w[k:]))

    tasks = {"acceptability": [], "order": [], "same_sentence": [], "cloze": [], "sentiment": []}
    for s in sentences[:3000]:
        w = s.split()
        if len(encode(s)) + 3 > n_ctx or len(set(w)) < 2:
            continue
        if rng.randrange(2):
            tasks["acceptability"].append({"text": encode(s), "label": 1})
        else:
            shuffled = w[:]
            while shuffled == w:
                rng.shuffle(shuffled)
            tasks["acceptability"].append({"text": encode(" ".join(shuffled)), "label": 0})
    for s in sentences[3000:6000]:
        a, b = halves(s)
        if fits(a, b):
            label = rng.randrange(2)
            tasks["order"].append({"premise": a, "hypothesis": b, "label": 1} if label else
                                  {"premise": b, "hypothesis": a, "label": 0})
    for s in sentences[6000:9000]:
        a, b = halves(s)
        label = rng.randrange(2)
        if not label:
            b = halves(sentences[rng.randrange(len(sentences))])[1]
        if rng.randrange(2):
            a, b = b, a
        if fits(a, b):
            tasks["same_sentence"].append({"a": a, "b": b, "label": label})
    words = [st.split() for st in stories]
    for w in words:
        other = words[rng.randrange(len(words))]
        if len(w) < 50 or other is w or len(other) < 10:
            continue
        p, q = rng.randint(30, len(w) - 4), rng.randint(0, len(other) - 4)
        context, true, wrong = encode(" ".join(w[p - 30:p])), encode(" ".join(w[p:p + 4])), encode(" ".join(other[q:q + 4]))
        if fits(context, true) and fits(context, wrong):
            label = rng.randrange(2)
            tasks["cloze"].append({"context": context, "answers": [true, wrong] if label == 0 else [wrong, true],
                                   "label": label})
    found = {0: [], 1: []}
    for st in stories:
        m = re.search(r"\b(was|were|felt) very (happy|sad)\b", st)
        if m:
            found[0 if m.group(2) == "happy" else 1].append({"text": encode(st[:m.end(1)])[-(n_ctx - 8):],
                                                            "label": 0 if m.group(2) == "happy" else 1})
    k = min(len(found[0]), len(found[1]))
    tasks["sentiment"] = found[0][:k] + found[1][:k]
    rng.shuffle(tasks["sentiment"])
    return tasks


PAPER_TABLE5 = [("full model (aux LM)", 74.7), ("no pre-training", 59.9), ("no aux LM", 75.0), ("LSTM with aux LM", 69.1)]
TASKS = [("acceptability", "classification"), ("order", "entailment"), ("same_sentence", "similarity"),
         ("cloze", "multiple_choice")]
N_TRAIN, N_TEST, N_PROBE = 500, 400, 200


def zero_shot_scores(model, tasks, words):
    """Accuracy of the three zero-shot heuristics on the last N_PROBE examples of each task.

    The acceptability threshold is the median score of the probe sentences (half of them are shuffled), so it needs
    no labels."""
    cloze, acc, sent = (tasks[k][-N_PROBE:] for k in ("cloze", "acceptability", "sentiment"))
    out = {"cloze": sum(zero_shot(model, "cloze", ex, words) == ex["label"] for ex in cloze) / len(cloze)}
    scores = [avg_logprob(model, [words["eos"]], ex["text"]) for ex in acc]
    threshold = float(np.median(scores))
    out["acceptability"] = sum((s >= threshold) == (ex["label"] == 1) for s, ex in zip(scores, acc)) / len(acc)
    preds = [zero_shot(model, "sentiment", ex, words) for ex in sent]
    out["sentiment"] = sum(p == ex["label"] for p, ex in zip(preds, sent)) / len(sent)
    out["sad_share"] = sum(preds) / len(preds)
    return out


@torch.no_grad()
def held_out_loss(model, stream, n_ctx):
    """lm_loss over consecutive n_ctx-token windows of a stream the model never trained on."""
    model.eval()
    n = len(stream) // n_ctx
    idx = stream[:n * n_ctx].view(n, n_ctx)
    return float(lm_loss(model(idx)[0], idx))


def main():
    t0 = time.time()
    stories = load_stories()
    pre, held = stories[:8000], stories[8000:]

    # ---- 1. tokens ----
    counts = collections.Counter(w for st in pre[:4000] for w in split_words(st))
    alphabet = sorted({c for w in counts for c in w})
    frequent = {w: c for w, c in counts.items() if c >= 3}
    tok = BPETokenizer(learn_bpe(frequent, 400), alphabet)
    eos = tok.ids["<eos>"]
    stream, valid = [], []
    for st in pre:
        stream += tok.encode(st) + [eos]
    for st in held[:300]:
        valid += tok.encode(st) + [eos]
    stream, valid = torch.tensor(stream), torch.tensor(valid)
    n_words = sum(len(split_words(st)) for st in pre)
    print(f"[1] TinyStories: {len(pre):,} stories for pre-training, {len(held):,} held out for the labelled tasks.")
    print(f"    BPE: 400 merges learned on the {len(frequent):,} words seen at least 3 times in the first 4,000 stories")
    print(f"    (paper: 40,000 merges on BooksCorpus); vocabulary {len(tok)} tokens. Pre-training stream {len(stream):,} tokens")
    print(f"    for {n_words:,} words ({len(stream) / n_words:.2f} tokens per word); 'grandmother' -> {tok.encode_word('grandmother')}")
    tasks = make_tasks(held, tok.encode, n_ctx=64, seed=0)
    print("    labelled tasks built from held-out stories, labels known by construction: " +
          ", ".join(f"{k} {len(v):,}" for k, v in tasks.items()))
    print(f"    the first {N_TRAIN} examples of a task train, the last {N_TEST} test; classes are balanced (chance 0.50).")

    # ---- 2. pre-training, with the zero-shot heuristics tracked ----
    torch.manual_seed(0)
    model = GPT1(len(tok), n_ctx=64, d_model=64, n_layers=4, n_heads=4, d_ff=256, dropout=0.1)
    fresh = copy.deepcopy(model)
    n_steps, warmup = 600, 60
    print(f"\n[2] GPT1 with 4 post-norm blocks, d = 64, 4 heads, d_ff = 256, 64 learned positions and a tied output layer:")
    print(f"    {sum(p.numel() for p in model.parameters()):,} parameters (paper: 12 blocks, d = 768, 12 heads, d_ff = 3072, 512"
          " positions). N(0, 0.02^2) init, GELU, dropout 0.1, weight decay 0.01 on weights only, as in the paper.")
    print(f"    Changed: {n_steps} updates of 32 x 64 tokens, peak lr 2e-3, warm-up {warmup}, cosine to 0 (paper: 100 epochs of")
    print("    64 x 512 tokens, peak 2.5e-4, warm-up 2,000, cosine to 0).")
    words = {"eos": eos, "very": tok.encode("very"), "happy": tok.encode("happy"), "sad": tok.encode("sad")}
    curve = [(0, held_out_loss(model, valid, 64), zero_shot_scores(model, tasks, words))]

    def watch(step, m):
        if step % 200 == 0:
            curve.append((step, held_out_loss(m, valid, 64), zero_shot_scores(m, tasks, words)))

    torch.manual_seed(1)
    losses = pretrain(model, stream, n_steps, 32, 2e-3, warmup, weight_decay=0.01,
                      generator=torch.Generator().manual_seed(0), callback=watch)
    print(f"    zero-shot heuristics during pre-training ({N_PROBE} test examples each, language model only, chance 0.50):")
    print("      update  train loss  held-out loss (perplexity)  cloze, RACE rule  acceptability, CoLA rule  sentiment, SST-2 rule")
    for step, v, z in curve:
        train = float(np.mean(losses[max(0, step - 20):step])) if step else math.log(len(tok))
        print(f"      {step:6d}  {train:10.3f}  {v:13.3f} ({math.exp(v):6.1f})  {z['cloze']:16.3f}  {z['acceptability']:24.3f}"
              f"  {z['sentiment']:9.3f} (says sad {z['sad_share']:.2f})")
    print("    (update 0 train loss: log V, a uniform guess.) Paper: token-level perplexity 18.4 on BooksCorpus with its own")
    print("    tokens (not comparable with ours); its heuristics rise steadily over pre-training (normalized curves only).")

    # ---- 3. fine-tuning: no pre-training, pre-training without and with the auxiliary LM loss ----
    print(f"\n[3] Fine-tuning, {N_TRAIN} labels per task: batch 32, 3 epochs, linear decay, 0.2% warm-up, classifier dropout 0.1,")
    print(f"    lambda 0.5 as in the paper; changed: lr 1e-3 (paper: 6.25e-5). Test accuracy on {N_TEST} examples (chance 0.50):")
    runs = [("no pre-training", fresh, 0.5), ("pre-trained, no aux LM", model, 0.0), ("pre-trained, aux LM", model, 0.5)]
    print("      " + " " * 24 + "".join(f"{name:>15s}" for name, _ in TASKS) + "    average")
    results = {}
    for label, base, lam in runs:
        accs = []
        for name, kind in TASKS:
            m, head, special = fine_tune(base, kind, tasks[name][:N_TRAIN], 2, lam=lam, seed=0)
            accs.append(accuracy(m, head, special, kind, tasks[name][-N_TEST:]))
        results[label] = accs
        print(f"      {label:24s}" + "".join(f"{a:15.3f}" for a in accs) + f"    {np.mean(accs):.3f}")
    z = curve[-1][2]
    print(f"      {'zero-shot (no labels)':24s}{z['acceptability']:15.3f}{'-':>15s}{'-':>15s}{z['cloze']:15.3f}"
          f"    ({N_PROBE} test examples)")
    full, nopre, noaux = (float(np.mean(results[k])) for k in ("pre-trained, aux LM", "no pre-training", "pre-trained, no aux LM"))
    print(f"    ours: pre-training adds {100 * (full - nopre):.1f} points to the average; the auxiliary loss changes it by"
          f" {100 * (full - noaux):+.1f}.")
    weak = [name for (name, _), a in zip(TASKS, results["pre-trained, aux LM"]) if a < 0.6]
    if weak:
        print(f"    on {' and '.join(weak)} no variant gets far above chance from {N_TRAIN} labels and 3 epochs", end="")
        cloze_ft = results["pre-trained, aux LM"][3]
        print(f"; the zero-shot cloze rule ({z['cloze']:.3f}) beats fine-tuning ({cloze_ft:.3f})." if "cloze" in weak and z["cloze"] > cloze_ft else ".")
    print("    paper (average score of its ablation table): " + ", ".join(f"{k} {v}" for k, v in PAPER_TABLE5) + ":")
    print("    pre-training adds 14.8; the auxiliary loss helps the larger datasets and not the smaller ones.")

    # ---- 4. number of layers transferred ----
    print("\n[4] Layers transferred: the embeddings and the first k blocks start from pre-training, the rest from scratch;")
    print(f"    fine-tuned on 'order' (entailment, aux LM, {N_TRAIN} labels), tested on {N_TEST}:")
    accs = []
    for k in range(4):
        m, head, special = fine_tune(model, "entailment", tasks["order"][:N_TRAIN], 2, lam=0.5, n_transfer=k, seed=0)
        accs.append(accuracy(m, head, special, "entailment", tasks["order"][-N_TEST:]))
    accs.append(results["pre-trained, aux LM"][1])
    print("      blocks transferred   none (no pre-training)  " + "  ".join(f"{k:5d}" for k in range(5)))
    print(f"      test accuracy        {results['no pre-training'][1]:22.3f}  " + "  ".join(f"{a:5.3f}" for a in accs))
    print("    paper (MultiNLI and RACE): transferring the embeddings helps and each block adds more, up to 9% for full")
    print("    transfer on MultiNLI.")
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()

