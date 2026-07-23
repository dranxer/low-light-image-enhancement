"""Train / evaluate the self-attention MIRNet."""
from __future__ import annotations

import argparse
import pathlib

import tensorflow as tf

from .data import build_dataset
from .metrics import charbonnier_loss, psnr, ssim
from .model import build_model


def parse_args():
    p = argparse.ArgumentParser(description="Self-attention MIRNet trainer")
    p.add_argument("--data-dir", required=True, help="Folder with low/ and high/ subfolders")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--filters", type=int, default=64)
    p.add_argument("--out", default="runs")
    p.add_argument("--weights", default=None, help="Warm-start / eval weights")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(filters=args.filters)
    if args.weights:
        model.load_weights(args.weights)
        print(f"Loaded weights from {args.weights}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss=charbonnier_loss,
        metrics=[psnr, ssim],
    )

    if args.eval_only:
        val = build_dataset(args.data_dir, training=False)
        results = model.evaluate(val, return_dict=True)
        print({k: round(float(v), 4) for k, v in results.items()})
        return

    train = build_dataset(args.data_dir, args.patch_size, args.batch_size, training=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(out / "best.weights.h5"), monitor="psnr", mode="max",
            save_best_only=True, save_weights_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="psnr", mode="max", factor=0.5, patience=8, min_lr=1e-6),
        tf.keras.callbacks.TensorBoard(log_dir=str(out / "logs")),
    ]

    model.fit(train, epochs=args.epochs, callbacks=callbacks)
    model.save_weights(str(out / "last.weights.h5"))
    print(f"Done. Weights in {out}/")


if __name__ == "__main__":
    main()
