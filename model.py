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

