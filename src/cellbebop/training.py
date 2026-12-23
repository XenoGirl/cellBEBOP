"""Training data and network architecture of the division CNN.

Methods section "Cell division quantification": events were annotated as napari
points (one CSV per class and recording). Each annotation becomes a
5 x 48 x 48 (T x Y x X) patch of both channels centred on the point. Patches of
each recording are split 80/20 into training and validation sets, stratified by
class; only training patches are augmented. The network is a compact 3D CNN
trained with Adam (learning rate 1e-4) and sparse categorical cross-entropy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tifffile import imread, memmap

from .inference import CLASS_NAMES
from .progress import progress_bar, report

#: napari point columns and their meaning.
ANNOTATION_COLUMNS = {"axis-0": "T", "axis-1": "Y", "axis-2": "X"}


def load_annotations(path) -> pd.DataFrame:
    """Read a napari points CSV (``axis-0, axis-1, axis-2``) as integer ``T, Y, X`` rows."""
    table = pd.read_csv(path)[list(ANNOTATION_COLUMNS)].rename(columns=ANNOTATION_COLUMNS)
    return table.round().astype(int)


def load_training_dataset(image_path, csv_paths: dict, channels: int = 2):
    """Load one annotated recording.

    Args:
        image_path: Two-channel movie stored as (T, C, Y, X).
        csv_paths: Annotation CSV per class name (see :data:`cellbebop.inference.CLASS_NAMES`).
        channels: Expected number of channels.

    Returns:
        The movie as (T, Y, X, C), the layout the network expects, and a dict of
        annotation tables per class. Uncompressed TIFFs are memory-mapped, so only
        the patches that are cut out are read into memory.
    """
    try:
        image = memmap(image_path, mode="r")
    except ValueError:  # compressed file: read it completely
        image = imread(image_path)
    if image.ndim != 4 or image.shape[1] != channels:
        raise ValueError(f"Expected a TCYX image with {channels} channels, got {image.shape}.")
    image = np.transpose(image, (0, 2, 3, 1))
    return image, {name: load_annotations(csv_paths[name]) for name in CLASS_NAMES}


def is_valid_event(t, y, x, image, patch_t: int = 5, patch_yx: int = 48) -> bool:
    """True if a complete patch around (t, y, x) fits inside the movie."""
    return (
        t - patch_t // 2 >= 0 and t + patch_t // 2 < image.shape[0]
        and y - patch_yx // 2 >= 0 and y + patch_yx // 2 < image.shape[1]
        and x - patch_yx // 2 >= 0 and x + patch_yx // 2 < image.shape[2]
    )


def extract_patch(image, t, y, x, patch_t: int = 5, patch_yx: int = 48) -> np.ndarray:
    """Cut a (patch_t, patch_yx, patch_yx, C) patch centred on (t, y, x)."""
    return image[
        t - patch_t // 2:t + patch_t // 2 + 1,
        y - patch_yx // 2:y + patch_yx // 2,
        x - patch_yx // 2:x + patch_yx // 2,
        :,
    ]


def collect_patches(image, events: dict, patch_t: int = 5, patch_yx: int = 48, verbose: bool = False):
    """Cut a patch for every annotation that has a complete patch.

    Args:
        image, events: Movie and annotation tables from :func:`load_training_dataset`.
        patch_t, patch_yx: Patch size.
        verbose: Show a progress bar over the annotations.

    Returns:
        Patches (N, T, Y, X, C) and their class numbers (index in ``CLASS_NAMES``).
    """
    patches, labels = [], []
    points = [
        (label, *point)
        for label, name in enumerate(CLASS_NAMES)
        for point in events[name][["T", "Y", "X"]].itertuples(index=False, name=None)
    ]
    for label, t, y, x in progress_bar(points, verbose, "Cutting patches", unit="patch"):
        if is_valid_event(t, y, x, image, patch_t, patch_yx):
            patch = extract_patch(image, t, y, x, patch_t, patch_yx)
            patches.append(np.array(patch))  # copy: reads memory-mapped pixels here, not after the loop
            labels.append(label)
    patches = np.array(patches)
    return patches.astype(patches.dtype.newbyteorder("=")), np.array(labels)


def augment_patch(patch, rng: np.random.Generator, flip: bool = True, noise_sigma: float | None = 0.1):
    """Make one augmented copy: random left-right and up-down flips, then Gaussian noise (sigma 0.1)."""
    if flip and rng.random() < 0.5:
        patch = np.flip(patch, axis=2)
    if flip and rng.random() < 0.5:
        patch = np.flip(patch, axis=1)
    if noise_sigma is not None:
        patch = patch + rng.normal(0, noise_sigma, patch.shape)
    return patch


def build_training_sets(datasets: dict, patch_t=5, patch_yx=48, validation_fraction=0.2,
                        flip=True, noise_sigma=0.1, seed=42, verbose=False):
    """Build training and validation sets from several annotated recordings.

    Patches of each recording are split separately into training and validation
    (stratified by class), so every recording contributes to both. Each training
    patch is kept and one augmented copy is added; validation patches are never
    augmented.

    Args:
        datasets: ``{name: (image, events)}`` from :func:`load_training_dataset`.
        patch_t, patch_yx: Patch size.
        validation_fraction: Fraction of each recording used for validation (0.2).
        flip, noise_sigma: Augmentation settings.
        seed: Random seed for the split and the augmentation.
        verbose: Report each recording and show progress bars.

    Returns:
        ``X_train, Y_train, X_val, Y_val``.
    """
    rng = np.random.default_rng(seed)
    train_x, train_y, val_x, val_y = [], [], [], []
    for number, (name, (image, events)) in enumerate(datasets.items(), start=1):
        report(f"[{number}/{len(datasets)}] {name}", verbose)
        patches, labels = collect_patches(image, events, patch_t, patch_yx, verbose)
        x_train, x_val, y_train, y_val = train_test_split(
            patches, labels, test_size=validation_fraction, stratify=labels, random_state=seed
        )
        val_x.extend(x_val)
        val_y.extend(y_val)
        pairs = zip(x_train, y_train)
        for patch, label in progress_bar(pairs, verbose, "Augmenting", total=len(x_train), unit="patch"):
            train_x.append(patch)
            train_y.append(label)
            if flip:
                train_x.append(augment_patch(patch, rng, flip, noise_sigma))
                train_y.append(label)
    return np.stack(train_x), np.array(train_y), np.stack(val_x), np.array(val_y)


def build_model(input_shape, n_classes: int = len(CLASS_NAMES), learning_rate: float = 1e-4):
    """Create the 3D CNN.

    Three blocks of 3D convolution (32, 64, 128 filters, 3 x 3 x 3), batch
    normalization and ReLU. The first block pools only in space, the second in
    space and time, and the third averages over the whole patch. A dense layer
    of 128 units with 30% dropout leads to a softmax over the four classes.

    Args:
        input_shape: Patch shape (T, Y, X, C), e.g. (5, 48, 48, 2).
        n_classes: Number of classes.
        learning_rate: Adam learning rate.

    Returns:
        A compiled Keras model.
    """
    from tensorflow.keras import layers, models, optimizers

    inputs = layers.Input(shape=input_shape)
    x = inputs
    for filters, pool in ((32, (1, 2, 2)), (64, (2, 2, 2)), (128, None)):
        x = layers.Conv3D(filters, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPool3D(pool)(x) if pool else layers.GlobalAveragePooling3D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    model = models.Model(inputs, layers.Dense(n_classes, activation="softmax")(x))
    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
