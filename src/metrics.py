"""Losses and image-quality metrics."""
import tensorflow as tf


def charbonnier_loss(y_true, y_pred, eps: float = 1e-3):
    """Smooth L1 variant; more robust than MSE for restoration."""
    return tf.reduce_mean(tf.sqrt(tf.square(y_true - y_pred) + eps ** 2))


def psnr(y_true, y_pred):
    return tf.reduce_mean(tf.image.psnr(y_true, y_pred, max_val=1.0))


def ssim(y_true, y_pred):
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
