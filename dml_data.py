"""
TinyStories data adapter for the GPT-1 project.

This module recreates the small API expected by scaffold.py:

    import dml_data
    stories = dml_data.load("tinystories").stories

The stories are downloaded from the public Hugging Face TinyStories dataset.
No dataset files need to be placed in the project directory manually.

Install the dependency once with:
    python -m pip install datasets

The loader defaults to 10,000 stories, which covers the scaffold's
8,000-story pre-training split plus its held-out split.
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class StoryDataset:
    """Container matching the interface expected by scaffold.py."""

    stories: List[str]


def load(
    name: str = "tinystories",
    limit: int = 10_000,
    split: str = "train",
    cache_dir: Optional[str] = None,
) -> StoryDataset:
    """
    Load stories from the public TinyStories dataset on Hugging Face.

    Parameters
    ----------
    name:
        Dataset name. Currently only ``"tinystories"`` is supported.
    limit:
        Maximum number of stories to retrieve. The project scaffold needs
        at least 8,400; the default of 10,000 provides a small buffer.
        Pass ``None`` to iterate over the complete selected split.
    split:
        Hugging Face dataset split. Defaults to ``"train"``.
    cache_dir:
        Optional directory for the Hugging Face datasets cache.

    Returns
    -------
    StoryDataset
        An object whose ``stories`` attribute is a list of story strings.

    Raises
    ------
    ValueError
        If an unsupported dataset name is supplied or limit is invalid.
    ImportError
        If the ``datasets`` package is not installed.
    RuntimeError
        If the dataset cannot be downloaded or contains too few stories.
    """
    normalized_name = name.strip().lower().replace("_", "").replace("-", "")
    if normalized_name not in {"tinystories", "roneneldantinystories"}:
        raise ValueError(
            f"Unsupported dataset {name!r}. This adapter supports 'tinystories'."
        )

    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive integer or None.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The Hugging Face 'datasets' package is required to download "
            "TinyStories. Install it with: python -m pip install datasets"
        ) from exc

    try:
        # Streaming avoids downloading and retaining the entire large dataset.
        dataset = load_dataset(
            "roneneldan/TinyStories",
            split=split,
            streaming=True,
            cache_dir=cache_dir,
        )

        stories = []
        for row in dataset:
            # The published TinyStories dataset stores each story in "text".
            story = row.get("text")
            if isinstance(story, str):
                story = story.strip()
                if story:
                    stories.append(story)

            if limit is not None and len(stories) >= limit:
                break

    except Exception as exc:
        raise RuntimeError(
            "Unable to download/read TinyStories from Hugging Face. "
            "Check your internet connection and try again. Original error: "
            f"{exc}"
        ) from exc

    if not stories:
        raise RuntimeError(
            "TinyStories was loaded, but no non-empty stories were found. "
            "Check the dataset split and your internet connection."
        )

    if limit is not None and len(stories) < limit:
        # A smaller result can be legitimate for a non-default split, but the
        # project scaffold specifically needs at least 8,400 stories.
        if len(stories) < 8_400:
            raise RuntimeError(
                f"Only {len(stories)} stories were loaded. The supplied "
                "scaffold.py expects at least 8,400 stories (8,000 for "
                "pre-training and a held-out set). Try another split or "
                "increase the requested limit."
            )

    return StoryDataset(stories=stories)


if __name__ == "__main__":
    # A quick standalone check:
    data = load("tinystories")
    print(f"Loaded {len(data.stories):,} TinyStories stories.")
    print("First story:")
    print(data.stories[0][:500])
