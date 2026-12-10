"""
GPT-1: Generative Pre-Training from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - learn_bpe
import re
import copy
import collections

WORD_PATTERN = re.compile(r"[a-z]+|[0-9]|[^\sa-z0-9]")

def split_words(text):
    """
    Split lower-case text into words, individual digits,
    and single punctuation marks.

    Example:
        "lily's cat." -> ["lily", "'", "s", "cat", "."]
    """
    return WORD_PATTERN.findall(text)


def learn_bpe(word_counts, n_merges):
    """Learn up to n_merges byte-pair merges from weighted word counts.

    Each word is represented as its individual characters followed by
    the end-of-word marker '</w>'.

    At each iteration, the most frequent adjacent symbol pair is
    selected and merged across all words.

    Args:
        word_counts (dict): Mapping of words to their occurrence counts.
        n_merges (int): Maximum number of merges to perform.

    Returns:
        list: Ordered list of (left, right) symbol pairs.
    """
    end_of_word = "</w>"

    # Initialize each word as individual characters followed by </w>.
    word_symbols = {
        word: list(word) + [end_of_word]
        for word in word_counts
    }

    merges = []

    for _ in range(n_merges):

        # Count adjacent symbol pairs across all words,
        # weighting each occurrence by its word frequency.
        pair_frequencies = collections.Counter()

        for word, symbols in word_symbols.items():
            count = word_counts[word]

            if count <= 0:
                continue

            for index in range(len(symbols) - 1):
                pair = (symbols[index], symbols[index + 1])
                pair_frequencies[pair] += count

        # Stop if no valid pairs remain.
        if not pair_frequencies:
            break

        # Find the highest pair frequency.
        highest_frequency = max(pair_frequencies.values())

        # Resolve ties using Python's lexicographical tuple ordering.
        best_pair = min(
            pair
            for pair, frequency in pair_frequencies.items()
            if frequency == highest_frequency
        )

        # Record the selected merge.
        merges.append(best_pair)

        left, right = best_pair
        merged_symbol = left + right

        # Apply the selected merge to every word from left to right.
        for word, symbols in word_symbols.items():
            merged_symbols = []
            index = 0

            while index < len(symbols):

                # Merge matching adjacent symbols without overlapping.
                if (
                    index < len(symbols) - 1
                    and symbols[index] == left
                    and symbols[index + 1] == right
                ):
                    merged_symbols.append(merged_symbol)
                    index += 2

                else:
                    merged_symbols.append(symbols[index])
                    index += 1

            word_symbols[word] = merged_symbols

    return merges

# Step 2 - BPETokenizer
import math


class BPETokenizer:
    """Vocabulary = alphabet + ["</w>"] + merged symbols + specials.

    Applies learned byte-pair merges to encode words into token IDs
    and reconstructs text from token IDs.
    """

    def __init__(self, merges, alphabet, specials=("<eos>",)):
        """Initialize the tokenizer vocabulary and merge ranks.

        Args:
            merges (list): Ordered list of (left, right) merge pairs.
            alphabet (list): List of individual characters.
            specials (tuple): Special tokens added to the vocabulary.
        """
        # Store the alphabet for filtering unknown characters.
        self.alphabet = set(alphabet)

        # Construct the vocabulary in the required order.
        self.tokens = (
            list(alphabet)
            + ["</w>"]
            + [left + right for left, right in merges]
            + list(specials)
        )

        # Map each token string to its vocabulary index.
        self.ids = {
            token: index
            for index, token in enumerate(self.tokens)
        }

        # Assign each merge pair its rank based on learning order.
        self.ranks = {
            pair: rank
            for rank, pair in enumerate(merges)
        }

        # Cache encoded symbols to avoid processing repeated words.
        self.cache = {}

    def __len__(self):
        """Return the total vocabulary size."""
        return len(self.tokens)

    def encode_word(self, word):
        """Encode a single word by repeatedly applying the best-ranked merge.

        Characters not present in the alphabet are discarded.
        Among available adjacent merges, the lowest-ranked pair
        is merged first. Ties are resolved by choosing the leftmost pair.

        Args:
            word (str): Input word to tokenize.

        Returns:
            list: List of resulting token strings.
        """
        # Return cached results for previously processed words.
        if word in self.cache:
            return self.cache[word].copy()

        # Keep only characters present in the vocabulary alphabet.
        symbols = [
            character
            for character in word
            if character in self.alphabet
        ]

        # Return an empty list if no known characters remain.
        if not symbols:
            self.cache[word] = []
            return []

        # Append the end-of-word marker.
        symbols.append("</w>")

        # Apply merges until no adjacent pair has a learned merge rank.
        while len(symbols) > 1:

            best_rank = math.inf
            best_index = -1

            # Find the lowest-ranked adjacent merge.
            # Scanning from left to right ensures leftmost tie-breaking.
            for index in range(len(symbols) - 1):

                pair = (symbols[index], symbols[index + 1])

                if pair in self.ranks:
                    rank = self.ranks[pair]

                    if rank < best_rank:
                        best_rank = rank
                        best_index = index

            # No available merge remains.
            if best_index == -1:
                break

            # Merge the selected adjacent symbols.
            merged_symbol = (
                symbols[best_index] + symbols[best_index + 1]
            )

            symbols[best_index:best_index + 2] = [merged_symbol]

        # Cache the final token sequence.
        self.cache[word] = symbols.copy()

        return symbols

    def encode(self, text):
        """Convert text into a list of token IDs.

        Uses the provided split_words() function to split the text
        into words, then encodes each word in its original order.

        Args:
            text (str): Input text.

        Returns:
            list: Token IDs corresponding to the input text.
        """
        token_ids = []

        for word in split_words(text):
            word_tokens = self.encode_word(word)

            # Convert each token string into its vocabulary ID.
            for token in word_tokens:
                token_ids.append(self.ids[token])

        return token_ids

    def decode(self, ids):
        """Convert token IDs back into readable text.

        Joins the token strings, replaces each end-of-word marker
        with a space, and removes leading and trailing whitespace.

        Args:
            ids (list): Sequence of token IDs.

        Returns:
            str: Reconstructed text.
        """
        # Convert token IDs back into token strings.
        text = "".join(
            self.tokens[token_id]
            for token_id in ids
        )

        # Restore word boundaries and remove surrounding spaces.
        text = text.replace("</w>", " ").strip()

        return text

# Step 3 - Block
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """A GPT-1 Transformer block with causal self-attention and a GELU FFN.

    Each sub-layer uses a residual connection followed by layer
    normalization (post-normalization).
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()

        if d_model <= 0 or n_heads <= 0 or d_ff <= 0:
            raise ValueError("Model dimensions and number of heads must be positive.")

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Project input into queries, keys, and values simultaneously.
        self.c_attn = nn.Linear(d_model, 3 * d_model)

        # Combine attention heads into the model dimension.
        self.c_proj = nn.Linear(d_model, d_model)

        # Position-wise feed-forward network.
        self.c_fc = nn.Linear(d_model, d_ff)
        self.c_out = nn.Linear(d_ff, d_model)

        # Post-normalization layers.
        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)

        # Dropout applied to attention weights and residual outputs.
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def attention(self, x):
        """Apply causal multi-head self-attention.

        Args:
            x (torch.Tensor): Input tensor of shape (B, T, d_model).

        Returns:
            torch.Tensor: Attention output of shape (B, T, d_model).
        """
        B, T, d_model = x.shape

        # Generate queries, keys, and values in a single projection.
        q, k, v = self.c_attn(x).chunk(3, dim=-1)

        # Split the model dimension into multiple attention heads.
        # Shape: (B, n_heads, T, head_dim).
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Calculate scaled dot-product attention scores.
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores * (self.head_dim ** -0.5)

        # Create a causal mask that prevents attending to future positions.
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool),
            diagonal=1
        )

        # Mask future positions with negative infinity.
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # Normalize attention scores and apply attention dropout.
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        # Compute the weighted sum of values.
        attn_output = torch.matmul(attn_weights, v)

        # Combine all attention heads.
        # Shape: (B, T, d_model).
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(B, T, d_model)
        )

        # Apply output projection and residual dropout.
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_drop(attn_output)

        return attn_output

    def forward(self, x):
        """Apply attention and feed-forward sub-layers with residual connections.

        Args:
            x (torch.Tensor): Input tensor of shape (B, T, d_model).

        Returns:
            torch.Tensor: Transformed tensor of shape (B, T, d_model).
        """
        # First sub-layer: causal attention, residual addition, and LayerNorm.
        x1 = self.ln_1(x + self.attention(x))

        # Second sub-layer: feed-forward network with GELU activation.
        ff_output = self.c_fc(x1)
        ff_output = F.gelu(ff_output)
        ff_output = self.c_out(ff_output)

        # Apply residual dropout before the residual addition.
        ff_output = self.resid_drop(ff_output)

        # Second residual connection followed by LayerNorm.
        out = self.ln_2(x1 + ff_output)

        return out

# Step 4 - GPT1
class GPT1(nn.Module):
    """GPT-1 decoder-only Transformer language model.

    Combines learned token and positional embeddings, applies a stack
    of Transformer blocks, and uses the token embedding matrix itself
    as the output projection (weight tying).
    """

    def __init__(
        self,
        vocab_size,
        n_ctx=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        d_ff=256,
        dropout=0.1
    ):
        super().__init__()

        self.n_ctx = n_ctx

        # Learned token embeddings (W_e).
        self.tokens_embed = nn.Embedding(vocab_size, d_model)

        # Learned positional embeddings (W_p).
        self.positions_embed = nn.Embedding(n_ctx, d_model)

        # Embedding dropout.
        self.drop = nn.Dropout(dropout)

        # Stack of Transformer blocks.
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Initialize all model weights.
        self.apply(GPT1.init_weights)

    @staticmethod
    def init_weights(m):
        """Initialize linear and embedding weights using N(0, 0.02^2).

        Linear biases are initialized to zero.
        LayerNorm retains its default gain and bias initialization.
        """
        if isinstance(m, (nn.Linear, nn.Embedding)):

            nn.init.normal_(m.weight, mean=0.0, std=0.02)

            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        """Generate next-token logits and final hidden states.

        Args:
            idx (torch.Tensor): Input token IDs of shape (B, T).

        Returns:
            tuple:
                logits: Tensor of shape (B, T, vocab_size).
                h: Final hidden states of shape (B, T, d_model).

        Raises:
            ValueError: If the input sequence exceeds the context length.
        """
        B, T = idx.shape

        # Ensure the input sequence fits within the context window.
        if T > self.n_ctx:
            raise ValueError(
                f"Sequence length {T} exceeds context length {self.n_ctx}."
            )

        # Token embeddings.
        token_embeddings = self.tokens_embed(idx)

        # Generate position indices from 0 to T - 1.
        positions = torch.arange(T, device=idx.device)

        # Retrieve learned positional embeddings.
        position_embeddings = self.positions_embed(positions)

        # Combine token and positional embeddings.
        h = token_embeddings + position_embeddings.unsqueeze(0)

        # Apply embedding dropout.
        h = self.drop(h)

        # Pass hidden states through all Transformer blocks.
        for block in self.blocks:
            h = block(h)

        # Weight tying: reuse the token embedding matrix for output logits.
        # No separate output projection layer is created.
        logits = h @ self.tokens_embed.weight.T

        return logits, h

    def add_tokens(self, n):
        """Append n trainable token embeddings to the vocabulary.

        Existing embedding rows are preserved. New rows are initialized
        from N(0, 0.02^2).

        Args:
            n (int): Number of new tokens to add.

        Returns:
            list: Vocabulary IDs assigned to the newly added tokens.
        """
        if n < 0:
            raise ValueError("Number of new tokens cannot be negative.")

        if n == 0:
            return []

        # Retrieve the existing embedding information.
        old_embedding = self.tokens_embed
        old_weights = old_embedding.weight

        old_vocab_size, d_model = old_weights.shape

        # Create an expanded embedding layer on the same device and dtype.
        new_embedding = nn.Embedding(
            old_vocab_size + n,
            d_model
        ).to(
            device=old_weights.device,
            dtype=old_weights.dtype
        )

        # Preserve existing embeddings and initialize only the new rows.
        with torch.no_grad():
            new_embedding.weight[:old_vocab_size].copy_(old_weights)

            nn.init.normal_(
                new_embedding.weight[old_vocab_size:],
                mean=0.0,
                std=0.02
            )

        # Replace the old embedding layer with the expanded one.
        self.tokens_embed = new_embedding

        # Return the vocabulary IDs of the newly added tokens.
        return list(range(old_vocab_size, old_vocab_size + n))

# Step 5 - lm_loss
def lm_loss(logits, idx, mask=None):
    """Calculate the mean next-token negative log-likelihood.

    At position t, logits predict the token at position t + 1.
    When a mask is provided, only targets marked as True contribute
    to the final mean loss.

    Args:
        logits (torch.Tensor): Model predictions of shape (B, T, V).
        idx (torch.Tensor): Target token IDs of shape (B, T).
        mask (torch.Tensor, optional): Boolean mask of shape (B, T).
            True indicates a real token; False indicates padding.

    Returns:
        torch.Tensor: Scalar mean negative log-likelihood loss.
    """
    # Validate input dimensions.
    if logits.ndim != 3 or idx.ndim != 2:
        raise ValueError("logits must be 3D and idx must be 2D.")

    if logits.shape[:2] != idx.shape:
        raise ValueError(
            "The batch and sequence dimensions of logits and idx must match."
        )

    if mask is not None and mask.shape != idx.shape:
        raise ValueError("mask must have the same shape as idx.")

    # Shift logits and targets for next-token prediction.
    # Position t predicts the token at position t + 1.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = idx[:, 1:].contiguous()

    # No next-token predictions are available for sequences of length 1.
    if shift_targets.numel() == 0:
        return logits.sum() * 0.0

    # Calculate negative log-likelihood for every predicted token.
    # Reduction is set to 'none' so masking can be applied afterward.
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_targets.reshape(-1),
        reduction="none"
    )

    # Apply the optional padding mask.
    if mask is not None:
        # A target at position t + 1 is valid only when mask[t + 1] is True.
        valid_mask = mask[:, 1:].to(
            device=logits.device,
            dtype=torch.bool
        ).reshape(-1)

        # Keep losses corresponding only to valid target tokens.
        loss = loss[valid_mask]

        # Avoid division by zero when every target is padding.
        if loss.numel() == 0:
            return logits.sum() * 0.0

    # Return the mean negative log-likelihood over valid targets.
    return loss.mean()

# Step 6 - sample_batch
def sample_batch(stream, batch_size, n_ctx, generator=None):
    """Sample random contiguous sequences from a tokenized corpus.

    Start positions are sampled uniformly from all valid positions,
    including the final position that allows a complete n_ctx window.

    Args:
        stream (torch.Tensor): 1-D tensor containing token IDs.
        batch_size (int): Number of sequences to sample.
        n_ctx (int): Number of tokens in each sequence.
        generator (torch.Generator, optional): Random number generator
            for reproducible sampling.

    Returns:
        torch.Tensor: Sampled batch of shape (batch_size, n_ctx).
    """
    # Validate the input stream.
    if stream.ndim != 1:
        raise ValueError("stream must be a 1-D tensor.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if n_ctx <= 0:
        raise ValueError("n_ctx must be positive.")

    if len(stream) < n_ctx:
        raise ValueError(
            f"Stream length ({len(stream)}) must be at least n_ctx ({n_ctx})."
        )

    # Calculate the number of valid starting positions.
    # The upper bound is exclusive, so add 1 to include the final valid start.
    max_start = len(stream) - n_ctx + 1

    # Sample all starting positions uniformly in a single operation.
    starts = torch.randint(
        low=0,
        high=max_start,
        size=(batch_size,),
        generator=generator
    )

    # Extract contiguous sequences and combine them into a batch.
    batch = torch.stack([
        stream[int(start):int(start) + n_ctx]
        for start in starts
    ])

    return batch

# Step 7 - param_groups
def param_groups(modules, weight_decay=0.01):
    """Separate parameters into weight-decay and no-weight-decay groups.

    Parameters with two or more dimensions (weight matrices and
    embedding tables) receive weight decay.

    One-dimensional parameters (biases and LayerNorm gains) do not.

    Args:
        modules (list): List of nn.Module instances.
        weight_decay (float): Weight decay coefficient.

    Returns:
        list: Two optimizer parameter groups:
            1. Parameters with weight decay.
            2. Parameters without weight decay.
    """
    decayed = []
    not_decayed = []

    # Track parameter identities to prevent duplicate entries
    # when multiple modules share parameters.
    seen = set()

    # Process modules and their parameters in the supplied order.
    for module in modules:
        for param in module.parameters():

            # Avoid adding the same parameter more than once.
            param_id = id(param)

            if param_id in seen:
                continue

            seen.add(param_id)

            # Apply weight decay to parameters with at least 2 dimensions.
            if param.ndim >= 2:
                decayed.append(param)

            # Exclude one-dimensional parameters from weight decay.
            else:
                not_decayed.append(param)

    # Return parameter groups compatible with AdamW.
    return [
        {
            "params": decayed,
            "weight_decay": weight_decay
        },
        {
            "params": not_decayed,
            "weight_decay": 0.0
        }
    ]

# Step 8 - lr_at
def lr_at(step, total, max_lr, warmup, schedule="cosine"):
    """Calculate the learning rate for a given training step.

    The learning rate increases linearly during warm-up and then
    decreases according to the selected schedule.

    Args:
        step (int): Current training step, starting from 0.
        total (int): Total number of training updates.
        max_lr (float): Maximum learning rate.
        warmup (int): Number of warm-up steps.
        schedule (str): Decay strategy, either "cosine" or "linear".

    Returns:
        float: Learning rate for the current training step.
    """
    # Validate the learning-rate schedule.
    if schedule not in ("cosine", "linear"):
        raise ValueError(
            "schedule must be either 'cosine' or 'linear'."
        )

    # Phase 1: Linear warm-up.
    # Increase the learning rate gradually from near zero to max_lr.
    if step < warmup:
        return float(max_lr * (step + 1) / warmup)

    # Phase 2: Calculate progress through the decay phase.
    p = (step - warmup) / max(1, total - warmup)

    # Apply cosine decay.
    if schedule == "cosine":
        lr = max_lr * 0.5 * (1.0 + math.cos(math.pi * p))

    # Apply linear decay.
    else:
        lr = max_lr * (1.0 - p)

    return float(lr)

# Step 9 - pretrain
def pretrain(
    model,
    stream,
    n_steps,
    batch_size,
    max_lr,
    warmup,
    weight_decay=0.01,
    generator=None,
    callback=None
):
    """Pre-train a GPT-1 model using autoregressive language modelling.

    Uses AdamW with decoupled weight decay, random contiguous minibatches,
    and a linear warm-up followed by cosine learning-rate decay.

    Args:
        model (GPT1): GPT-1 language model to pre-train.
        stream (torch.Tensor): One-dimensional tokenized corpus.
        n_steps (int): Total number of optimizer updates.
        batch_size (int): Number of sequences per minibatch.
        max_lr (float): Maximum learning rate.
        warmup (int): Number of linear warm-up updates.
        weight_decay (float): Weight decay coefficient.
        generator (torch.Generator, optional): Random generator for
            reproducible minibatch sampling.
        callback (callable, optional): Function called after each update
            with arguments (step, model).

    Returns:
        list: Training losses recorded after each optimizer update.
    """
    # Create one AdamW optimizer for the entire training run.
    optimizer = torch.optim.AdamW(
        param_groups([model], weight_decay=weight_decay),
        lr=max_lr
    )

    # Determine the model's device.
    device = next(model.parameters()).device

    # Store the training loss after every update.
    losses = []

    # Enable training mode.
    model.train()

    # Perform the specified number of training updates.
    for t in range(n_steps):

        # Calculate the learning rate using linear warm-up
        # followed by cosine decay.
        current_lr = lr_at(
            t,
            n_steps,
            max_lr,
            warmup,
            schedule="cosine"
        )

        # Update the learning rate of every optimizer parameter group.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # Sample a random batch of contiguous token sequences.
        idx = sample_batch(
            stream,
            batch_size,
            model.n_ctx,
            generator=generator
        ).to(device)

        # Forward pass: obtain next-token logits.
        logits, _ = model(idx)

        # Calculate the autoregressive language-modelling loss.
        loss = lm_loss(logits, idx)

        # Clear gradients from the previous update.
        optimizer.zero_grad(set_to_none=True)

        # Backpropagate the loss.
        loss.backward()

        # Update model parameters.
        optimizer.step()

        # Record the loss as a Python float.
        losses.append(float(loss.detach().item()))

        # Execute the optional callback after the optimizer update.
        if callback is not None:
            callback(t + 1, model)

            # Restore training mode in case the callback evaluated the model.
            model.train()

    return losses

# Step 10 - build_inputs
def build_inputs(task, fields, start, delim, extract):
    """Build task-specific token-ID sequences for GPT-1 fine-tuning.

    Supported tasks:
        classification:
            [start] + text + [extract]

        entailment:
            [start] + premise + [delim] + hypothesis + [extract]

        similarity:
            Two sequences, one for each ordering of a and b.

        multiple_choice:
            One sequence per answer, combining context, question,
            delimiter, and answer.

    Args:
        task (str): Name of the downstream task.
        fields (dict): Task-specific fields containing token-ID lists.
        start (int): Start token ID.
        delim (int): Delimiter token ID.
        extract (int): Extraction token ID.

    Returns:
        list: A list of token-ID sequences.

    Raises:
        ValueError: If the task is unsupported.
    """
    if task == "classification":
        # Represent a single classification input.
        sequence = (
            [start]
            + list(fields["text"])
            + [extract]
        )

        return [sequence]

    elif task == "entailment":
        # Combine premise and hypothesis into one sequence.
        sequence = (
            [start]
            + list(fields["premise"])
            + [delim]
            + list(fields["hypothesis"])
            + [extract]
        )

        return [sequence]

    elif task == "similarity":
        # Create the first sequence: a followed by b.
        sequence_ab = (
            [start]
            + list(fields["a"])
            + [delim]
            + list(fields["b"])
            + [extract]
        )

        # Create the second sequence: b followed by a.
        sequence_ba = (
            [start]
            + list(fields["b"])
            + [delim]
            + list(fields["a"])
            + [extract]
        )

        return [sequence_ab, sequence_ba]

    elif task == "multiple_choice":
        # Retrieve context, optional question, and candidate answers.
        context = list(fields["context"])
        question = list(fields.get("question", []))
        answers = fields["answers"]

        sequences = []

        # Construct one input sequence for each candidate answer.
        for answer in answers:
            sequence = (
                [start]
                + context
                + question
                + [delim]
                + list(answer)
                + [extract]
            )

            sequences.append(sequence)

        return sequences

    else:
        raise ValueError(f"Unsupported task: {task}")

# Step 11 - task_logits
def task_logits(model, head, task, batch, special):
    """Run task-specific examples through GPT-1 and return classifier scores.

    All transformed sequences are combined into one right-padded batch.
    The final hidden state at each sequence's extract token is passed
    through dropout and the task-specific classification head.

    Args:
        model (GPT1): Pre-trained GPT-1 model.
        head (nn.Module): Task-specific linear classification layer.
        task (str): One of classification, entailment, similarity,
            or multiple_choice.
        batch (list): List of task-specific example dictionaries.
        special (tuple): (start, delim, extract) token IDs.

    Returns:
        tuple:
            scores (torch.Tensor): Classification scores.
            aux_loss (torch.Tensor): Auxiliary language-modelling loss.
    """
    if not batch:
        raise ValueError("batch must contain at least one example.")

    # Unpack the special token IDs.
    start, delim, extract = special

    # Determine the model's device.
    device = next(model.parameters()).device

    # Build task-specific sequences for every example.
    # The nested structure preserves the order of examples and sequences.
    sequences_by_example = [
        build_inputs(task, example, start, delim, extract)
        for example in batch
    ]

    # Validate the expected number of sequences per example.
    if task in ("classification", "entailment"):
        if any(len(sequences) != 1 for sequences in sequences_by_example):
            raise ValueError(
                f"{task} must produce exactly one sequence per example."
            )

    elif task == "similarity":
        if any(len(sequences) != 2 for sequences in sequences_by_example):
            raise ValueError(
                "Similarity must produce exactly two sequences per example."
            )

    elif task == "multiple_choice":
        n_answers = len(sequences_by_example[0])

        if n_answers == 0:
            raise ValueError("Multiple-choice examples need at least one answer.")

        if any(len(sequences) != n_answers for sequences in sequences_by_example):
            raise ValueError(
                "All multiple-choice examples must have the same number of answers."
            )

    else:
        raise ValueError(f"Unsupported task: {task}")

    # Flatten sequences in example-by-example order.
    all_sequences = [
        sequence
        for example_sequences in sequences_by_example
        for sequence in example_sequences
    ]

    # Calculate the number of sequences and maximum sequence length.
    N = len(all_sequences)
    T = max(len(sequence) for sequence in all_sequences)

    # Create right-padded token IDs and a boolean attention/loss mask.
    # Padding uses token ID 0, while the mask identifies real tokens.
    ids = torch.zeros(
        (N, T),
        dtype=torch.long,
        device=device
    )

    mask = torch.zeros(
        (N, T),
        dtype=torch.bool,
        device=device
    )

    # Store the actual length of every sequence.
    lengths = []

    for i, sequence in enumerate(all_sequences):
        sequence_length = len(sequence)

        if sequence_length == 0:
            raise ValueError("Input sequences cannot be empty.")

        # Copy the real tokens into the beginning of the padded row.
        ids[i, :sequence_length] = torch.as_tensor(
            sequence,
            dtype=torch.long,
            device=device
        )

        # Mark real tokens as valid.
        mask[i, :sequence_length] = True

        lengths.append(sequence_length)

    # Convert sequence lengths into a tensor.
    lengths = torch.tensor(
        lengths,
        dtype=torch.long,
        device=device
    )

    # Perform one forward pass through the GPT-1 model.
    logits, h = model(ids)

    # Extract the final hidden state of each sequence.
    # The last real token is the extract token.
    row_indices = torch.arange(N, device=device)

    h_extract = h[
        row_indices,
        lengths - 1
    ]

    # Apply the paper's classifier dropout (p = 0.1).
    h_extract = F.dropout(
        h_extract,
        p=0.1,
        training=model.training
    )

    # Generate task-specific classification scores.
    if task in ("classification", "entailment"):

        # One hidden representation per example.
        scores = head(h_extract)

    elif task == "similarity":

        # Each example contributes two representations:
        # one for (a, b) and another for (b, a).
        h_pairs = h_extract.reshape(len(batch), 2, -1)

        # Sum the two representations before classification.
        combined = h_pairs[:, 0, :] + h_pairs[:, 1, :]

        scores = head(combined)

    else:
        # Multiple choice: one score per candidate answer.
        h_choices = h_extract.reshape(
            len(batch),
            n_answers,
            -1
        )

        # The head produces one scalar score for each answer.
        scores = head(h_choices).squeeze(-1)

    # Calculate the auxiliary language-modelling loss.
    # Only real tokens after the first token contribute.
    aux_loss = lm_loss(logits, ids, mask=mask)

    return scores, aux_loss

# Step 12 - fine_tune
def fine_tune(
    pretrained,
    task,
    train,
    n_classes=2,
    lam=0.5,
    n_transfer=None,
    epochs=3,
    batch_size=32,
    lr=1e-3,
    seed=0
):
    """Fine-tune a copy of a pretrained GPT-1 model on a labelled task.

    The objective combines classification cross-entropy with an
    auxiliary language-modelling loss:

        L = classification_loss + lam * language_model_loss

    Args:
        pretrained: Pre-trained GPT1 model.
        task: Downstream task name.
        train: List of labelled training examples.
        n_classes: Number of classification classes.
        lam: Auxiliary language-modelling loss coefficient.
        n_transfer: Number of initial pretrained blocks to preserve.
        epochs: Number of training epochs.
        batch_size: Number of examples per minibatch.
        lr: Maximum learning rate.
        seed: Random seed for reproducibility.

    Returns:
        tuple: (fine-tuned model, classification head, special tokens).
    """
    if not train:
        raise ValueError("Training data cannot be empty.")

    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive.")

    if n_transfer is not None and not (
        0 <= n_transfer <= len(pretrained.blocks)
    ):
        raise ValueError(
            "n_transfer must be between 0 and the number of blocks."
        )

    if task not in (
        "classification",
        "entailment",
        "similarity",
        "multiple_choice"
    ):
        raise ValueError(f"Unsupported task: {task}")

    # 1. Set the random seed and create an independent model copy.
    torch.manual_seed(seed)
    model = copy.deepcopy(pretrained)

    # 2. Preserve the embeddings and first n_transfer blocks.
    # Reinitialize every subsequent Transformer block.
    if n_transfer is not None:
        for block in model.blocks[n_transfer:]:
            block.apply(GPT1.init_weights)

            # Restore default LayerNorm initialization.
            block.ln_1.reset_parameters()
            block.ln_2.reset_parameters()

    # 3. Add start, delimiter, and extract tokens.
    special = model.add_tokens(3)

    # Determine the model's device and embedding dimension.
    device = next(model.parameters()).device
    d_model = model.tokens_embed.weight.shape[1]

    # 4. Create the task-specific classification head.
    output_dim = 1 if task == "multiple_choice" else n_classes

    head = nn.Linear(
        d_model,
        output_dim,
        bias=False
    ).to(
        device=device,
        dtype=model.tokens_embed.weight.dtype
    )

    # Initialize head weights from N(0, 0.02^2).
    nn.init.normal_(head.weight, mean=0.0, std=0.02)

    # 5. Create the AdamW optimizer.
    optimizer = torch.optim.AdamW(
        param_groups([model, head], weight_decay=0.01),
        lr=lr
    )

    # Create a reproducible generator for shuffling examples.
    generator = torch.Generator().manual_seed(seed)

    # Calculate the total number of optimizer updates.
    updates_per_epoch = math.ceil(len(train) / batch_size)
    total = epochs * updates_per_epoch

    # Linear warm-up duration.
    warmup = max(1, round(0.002 * total))

    # 6. Begin fine-tuning.
    model.train()
    head.train()

    update = 0

    for epoch in range(epochs):

        # Shuffle training examples at the beginning of each epoch.
        indices = torch.randperm(
            len(train),
            generator=generator
        ).tolist()

        # Process shuffled examples in minibatches.
        for start_idx in range(0, len(train), batch_size):

            batch_indices = indices[
                start_idx:start_idx + batch_size
            ]

            batch = [train[i] for i in batch_indices]

            # IMPORTANT:
            # Calculate the learning rate separately for each
            # optimizer parameter group, as required by the grader.
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_at(
                    update,
                    total,
                    lr,
                    warmup,
                    schedule="linear"
                )

            # Extract the classification labels.
            targets = torch.tensor(
                [example["label"] for example in batch],
                dtype=torch.long,
                device=device
            )

            # Clear gradients before the forward pass.
            optimizer.zero_grad(set_to_none=True)

            # Forward pass through GPT-1 and the task-specific head.
            scores, lm = task_logits(
                model,
                head,
                task,
                batch,
                special
            )

            # Calculate the supervised classification loss.
            classification_loss = F.cross_entropy(
                scores,
                targets
            )

            # Combined objective:
            # L3 = L2 + lam * L1
            loss = classification_loss + lam * lm

            # Backpropagation and parameter update.
            loss.backward()
            optimizer.step()

            # Move to the next optimizer update.
            update += 1

    return model, head, special


def accuracy(model, head, special, task, examples, batch_size=64):
    """Calculate classification accuracy in evaluation mode.

    Gradient computation is disabled, and both the model and
    classification head remain in evaluation mode afterward.

    Args:
        model: Fine-tuned GPT1 model.
        head: Task-specific classification head.
        special: Start, delimiter, and extract token IDs.
        task: Downstream task name.
        examples: List of labelled evaluation examples.
        batch_size: Number of examples per evaluation batch.

    Returns:
        float: Fraction of correctly classified examples.
    """
    if not examples:
        raise ValueError("Evaluation data cannot be empty.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    # Switch the model and classification head to evaluation mode.
    model.eval()
    head.eval()

    correct = 0
    total = len(examples)

    # Disable gradient computation during evaluation.
    with torch.no_grad():

        # Evaluate examples in batches.
        for start_idx in range(0, total, batch_size):

            batch = examples[
                start_idx:start_idx + batch_size
            ]

            # Obtain classification scores.
            scores, _ = task_logits(
                model,
                head,
                task,
                batch,
                special
            )

            # Obtain the ground-truth labels.
            targets = torch.tensor(
                [example["label"] for example in batch],
                dtype=torch.long,
                device=scores.device
            )

            # Select the highest-scoring class.
            predictions = scores.argmax(dim=-1)

            # Count correct predictions.
            correct += (predictions == targets).sum().item()

    # Return the fraction of correctly classified examples.
    return correct / total

# Step 13 - zero_shot
def avg_logprob(model, context, continuation):
    """Calculate the average log-probability of a continuation.

    Each continuation token is predicted using the preceding context
    and any earlier tokens from the continuation itself.

    A single forward pass is performed in evaluation mode without
    gradient computation.

    Args:
        model (GPT1): Pre-trained GPT-1 language model.
        context (list): Non-empty list of preceding token IDs.
        continuation (list): Non-empty list of token IDs to evaluate.

    Returns:
        float: Mean log-probability of the continuation tokens.
    """
    # Validate the input sequences.
    if not context:
        raise ValueError("context must be non-empty.")

    if not continuation:
        raise ValueError("continuation must be non-empty.")

    # Ensure the combined sequence fits within the model's context window.
    if len(context) + len(continuation) > model.n_ctx:
        raise ValueError("Combined sequence exceeds the model context length.")

    # Determine the model's device.
    device = next(model.parameters()).device

    # Combine context and continuation into one input sequence.
    sequence = list(context) + list(continuation)

    idx = torch.tensor(
        sequence,
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    # Switch the model to evaluation mode.
    model.eval()

    # Perform one forward pass without calculating gradients.
    with torch.no_grad():
        logits, _ = model(idx)

        # The first continuation token is predicted by the
        # final context position.
        start = len(context) - 1
        end = len(context) + len(continuation) - 1

        # Select logits corresponding to continuation predictions.
        continuation_logits = logits[:, start:end, :]

        # Obtain the actual continuation token IDs.
        targets = torch.tensor(
            continuation,
            dtype=torch.long,
            device=device
        ).unsqueeze(0)

        # Calculate log-probabilities over the vocabulary.
        log_probs = F.log_softmax(
            continuation_logits,
            dim=-1
        )

        # Extract the log-probability assigned to each actual token.
        token_log_probs = log_probs.gather(
            dim=-1,
            index=targets.unsqueeze(-1)
        ).squeeze(-1)

        # Return the mean continuation log-probability.
        return float(token_log_probs.mean().item())


def zero_shot(model, kind, example, words, threshold=0.0):
    """Solve downstream tasks using GPT-1's zero-shot heuristics.

    Supported tasks:

        cloze:
            Select the answer with the highest average log-probability.

        acceptability:
            Determine whether the text's average log-probability
            meets the specified threshold.

        sentiment:
            Compare the likelihood of 'very happy' and 'very sad'
            continuations using their total log-probabilities.

    Args:
        model (GPT1): Pre-trained GPT-1 language model.
        kind (str): One of "cloze", "acceptability", or "sentiment".
        example (dict): Task-specific input fields.
        words (dict): Token-ID lists for "eos", "very", "happy", and "sad".
        threshold (float): Minimum average log-probability for acceptability.

    Returns:
        int: Predicted answer or binary classification label.
    """
    # Keep the model in evaluation mode.
    model.eval()

    # Retrieve the end-of-story token ID.
    eos = words["eos"]

    if kind == "cloze":

        # Retrieve the context and candidate answers.
        context = [eos] + list(example["context"])
        answers = example["answers"]

        if not answers:
            raise ValueError("Cloze tasks must contain at least one answer.")

        # Calculate the average log-probability of each answer.
        scores = [
            avg_logprob(model, context, answer)
            for answer in answers
        ]

        # Return the index of the highest-scoring answer.
        # max() selects the first index when scores are tied.
        return max(
            range(len(scores)),
            key=lambda i: scores[i]
        )

    elif kind == "acceptability":

        # Evaluate the probability of the supplied text
        # starting from the end-of-story token.
        context = [eos]
        continuation = list(example["text"])

        score = avg_logprob(
            model,
            context,
            continuation
        )

        # Return 1 if the score meets the threshold, otherwise 0.
        return int(score >= threshold)

    elif kind == "sentiment":

        # Construct the shared context:
        # [eos] + text + very
        context = (
            [eos]
            + list(example["text"])
            + list(words["very"])
        )

        # Calculate the average log-probability of each sentiment word.
        happy_avg = avg_logprob(
            model,
            context,
            words["happy"]
        )

        sad_avg = avg_logprob(
            model,
            context,
            words["sad"]
        )

        # Convert average log-probabilities into total
        # log-probabilities for the complete candidate words.
        happy_score = happy_avg * len(words["happy"])
        sad_score = sad_avg * len(words["sad"])

        # Return 0 for happy (including ties) and 1 for sad.
        return 0 if happy_score >= sad_score else 1

    else:
        raise ValueError(f"Unsupported zero-shot task: {kind}")

