"""
GPT-1: Generative Pre-Training from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - learn_bpe
import collections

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

