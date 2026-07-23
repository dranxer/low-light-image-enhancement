"""Enhance a single low-light image with a trained model."""
from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf
from PIL import Image

from .model import build_model


def enhance(model, image: np.ndarray) -> np.ndarray:
    x = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    y = model(x, training=False)[0].numpy()
    return np.clip(y, 0.0, 1.0)


def main():
    p = argparse.ArgumentParser(description="Enhance one image")
    p.add_argument("--weights", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="enhanced.png")
    p.add_argument("--filters", type=int, default=64)
    args = p.parse_args()

    model = build_model(filters=args.filters)
    model.load_weights(args.weights)

    img = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.float32) / 255.0
    out = enhance(model, img)
    Image.fromarray((out * 255).astype("uint8")).save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
