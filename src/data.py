"""Paired low/high-light dataset loader with random-patch augmentation."""
from __future__ import annotations

import pathlib

import numpy as np
import tensorflow as tf


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def _list_pairs(data_dir: str):
    root = pathlib.Path(data_dir)
    low_dir, high_dir = root / "low", root / "high"
    if not low_dir.exists() or not high_dir.exists():
        raise FileNotFoundError(
            f"Expected '{low_dir}' and '{high_dir}'. "
            "Point --data-dir at a folder containing paired low/ and high/ subfolders."
        )
    lows = sorted(p for p in low_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    pairs = []
    for lp in lows:
        hp = high_dir / lp.name
        if hp.exists():
            pairs.append((str(lp), str(hp)))
    if not pairs:
        raise RuntimeError(f"No matching low/high filename pairs found under {root}")
    return pairs


def _read(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.convert_image_dtype(img, tf.float32)  # [0,1]


def _random_patch(low, high, patch):
    stacked = tf.concat([low, high], axis=-1)
    stacked = tf.image.random_crop(stacked, size=[patch, patch, 6])
    # shared geometric augmentation
    if tf.random.uniform(()) > 0.5:
        stacked = tf.image.flip_left_right(stacked)
    k = tf.random.uniform((), maxval=4, dtype=tf.int32)
    stacked = tf.image.rot90(stacked, k)
    return stacked[..., :3], stacked[..., 3:]


def build_dataset(data_dir: str, patch_size: int = 128, batch_size: int = 8,
                  training: bool = True) -> tf.data.Dataset:
    pairs = _list_pairs(data_dir)
    low_paths = tf.constant([p[0] for p in pairs])
    high_paths = tf.constant([p[1] for p in pairs])
    ds = tf.data.Dataset.from_tensor_slices((low_paths, high_paths))

    def _load(lp, hp):
        low, high = _read(lp), _read(hp)
        if training:
            low, high = _random_patch(low, high, patch_size)
        return low, high

    if training:
        ds = ds.shuffle(len(pairs), reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.batch(batch_size, drop_remainder=True)
    else:
        ds = ds.batch(1)
    return ds.prefetch(tf.data.AUTOTUNE)
