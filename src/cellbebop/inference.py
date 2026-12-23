"""Applying the trained division CNN to every segmented nucleus.

Methods section "Cell division quantification": for each segmented nucleus at
each time point the classifier predicts one of four classes:

* ``cell_fragments``: high-intensity nuclear objects, likely dying cells;
* ``metaphase``: the last frame before the cell separates;
* ``daughter_cell``: the first frame after separation;
* ``normal``: nuclei in all other states.

The input of the CNN is a 5 x 48 x 48 pixel (T x Y x X) patch of both channels
(membrane and nucleus) centred on the nucleus, spanning 2 frames before to
2 frames after it. Raw intensities are used, without normalization.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

from .progress import progress_bar

#: Class order of the network output (index = class number).
CLASS_NAMES = ("cell_fragments", "metaphase", "daughter_cell", "normal")


def segmentation_centroids(labels: np.ndarray, verbose: bool = False) -> pd.DataFrame:
    """Centroid of every segmented nucleus in every frame.

    Args:
        labels: Nucleus label stack (T, Y, X).
        verbose: Show a progress bar over the frames.

    Returns:
        One row per nucleus and frame: ``T``, ``Y``, ``X`` (integer pixels) and
        ``object_id`` (its label in that frame).
    """
    if labels.ndim != 3:
        raise ValueError(f"Expected TYX labels, got shape {labels.shape}.")
    rows = []
    for t, frame in enumerate(progress_bar(labels, verbose, "Finding nuclei", total=len(labels), unit="frame")):
        props = regionprops_table(frame, properties=("label", "centroid"))
        rows.extend(
            (t, int(y), int(x), int(label))
            for label, y, x in zip(props["label"], props["centroid-0"], props["centroid-1"])
        )
    return pd.DataFrame(rows, columns=["T", "Y", "X", "object_id"])


def predict_actions(
    image: np.ndarray,
    labels: np.ndarray,
    model,
    patch_t: int = 5,
    patch_yx: int = 48,
    batch_size: int = 16,
    class_names: tuple[str, ...] = CLASS_NAMES,
    verbose: bool = False,
) -> pd.DataFrame:
    """Predict the class probabilities of every segmented nucleus.

    A patch is cut around the centroid of each nucleus and passed to the CNN.
    Nuclei too close to the image border or to the first/last two frames have
    no complete patch and are left out of the table.

    Args:
        image: Two-channel movie as (T, Y, X, C), channels in the order used for
            training (membrane, nucleus). Transpose (T, C, Y, X) files first.
        labels: Nucleus label stack (T, Y, X), aligned with ``image``.
        model: Trained Keras model (``tensorflow.keras.models.load_model``).
        patch_t: Patch length in frames (odd).
        patch_yx: Patch width and height in pixels (even).
        batch_size: Patches per prediction batch.
        class_names: Class names in network output order.
        verbose: Show progress bars over the frames and the prediction batches.

    Returns:
        One row per nucleus and frame: ``T, Y, X, object_id``, the predicted class
        (``pred_class`` index, ``pred_label`` name), its probability ``pred_conf``,
        and the probability of each class (``prob_<class>``).
    """
    if image.ndim != 4 or labels.ndim != 3 or image.shape[:3] != labels.shape:
        raise ValueError(f"Expected matching TYXC image and TYX labels, got {image.shape} and {labels.shape}.")
    if patch_t < 1 or patch_t % 2 != 1 or patch_yx < 2 or patch_yx % 2 != 0 or batch_size < 1:
        raise ValueError("patch_t must be positive and odd; patch_yx positive and even; batch_size positive.")
    if not class_names:
        raise ValueError("class_names must not be empty.")

    objects = segmentation_centroids(labels, verbose)
    half_t, half_xy = patch_t // 2, patch_yx // 2
    valid = objects[
        (objects["T"] >= half_t) & (objects["T"] + half_t < image.shape[0])
        & (objects["Y"] >= half_xy) & (objects["Y"] + half_xy < image.shape[1])
        & (objects["X"] >= half_xy) & (objects["X"] + half_xy < image.shape[2])
    ].copy().reset_index(drop=True)
    if valid.empty:
        raise ValueError("No segmentation centroids have a complete inference patch.")

    probabilities = []
    starts = range(0, len(valid), batch_size)
    for start in progress_bar(starts, verbose, "Predicting classes", unit="batch"):
        rows = valid.iloc[start:start + batch_size]
        patches = np.stack([
            image[t - half_t:t + half_t + 1, y - half_xy:y + half_xy, x - half_xy:x + half_xy, :]
            for t, y, x in rows[["T", "Y", "X"]].itertuples(index=False, name=None)
        ])
        batch_probs = np.asarray(model.predict(patches, verbose=0))
        if batch_probs.shape != (len(rows), len(class_names)):
            raise ValueError(f"Model returned shape {batch_probs.shape}; expected {(len(rows), len(class_names))}.")
        probabilities.append(batch_probs)
    probs = np.concatenate(probabilities)
    valid["pred_class"] = probs.argmax(axis=1)
    valid["pred_label"] = [class_names[i] for i in valid["pred_class"]]
    valid["pred_conf"] = probs.max(axis=1)
    for index, name in enumerate(class_names):
        valid[f"prob_{name}"] = probs[:, index]
    return valid


def predicted_class_events(predictions: pd.DataFrame, class_name: str, threshold: float = 0.9) -> pd.DataFrame:
    """Select nuclei whose most likely class is ``class_name`` with probability >= ``threshold``.

    Used to pick metaphase and daughter cell events (probability >= 0.9 in the paper).

    Returns:
        ``T, Y, X, object_id, pred_conf`` of the selected nuclei.
    """
    selected = predictions[
        (predictions["pred_label"] == class_name) & (predictions["pred_conf"] >= threshold)
    ]
    return selected[["T", "Y", "X", "object_id", "pred_conf"]].copy()
