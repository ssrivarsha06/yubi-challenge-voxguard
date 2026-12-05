"""Seeded synthetic corpus of Indian collections calls with ground-truth labels."""

from voxguard.datagen.generator import (
    OOT_FAMILIES,
    SCENARIOS,
    TRAIN_FAMILIES,
    GenConfig,
    GeneratedDataset,
    format_amount,
    generate,
    indian_group,
    number_words,
    write_dataset,
)

__all__ = [
    "OOT_FAMILIES",
    "SCENARIOS",
    "TRAIN_FAMILIES",
    "GenConfig",
    "GeneratedDataset",
    "format_amount",
    "generate",
    "indian_group",
    "number_words",
    "write_dataset",
]
