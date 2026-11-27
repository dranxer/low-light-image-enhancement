"""
Self-attention MIRNet.

A compact re-implementation of the MIRNet restoration backbone (Zamir et al., ECCV 2020)
extended with a multi-head self-attention block on the coarsest feature branch so the
network can model long-range illumination context. Written in the Keras functional API.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, Model


# --------------------------------------------------------------------------- #
# Attention primitives
# --------------------------------------------------------------------------- #
def channel_attention(x, reduction: int = 8):
    """Squeeze-and-excitation style channel gating."""
    channels = x.shape[-1]
    s = layers.GlobalAveragePooling2D(keepdims=True)(x)
    s = layers.Conv2D(max(channels // reduction, 4), 1, activation="relu")(s)
    s = layers.Conv2D(channels, 1, activation="sigmoid")(s)
    return layers.Multiply()([x, s])


def spatial_attention(x):
    """Highlight informative spatial regions (dark vs. correctly exposed)."""
    avg_pool = layers.Lambda(lambda t: tf.reduce_mean(t, axis=-1, keepdims=True))(x)
    max_pool = layers.Lambda(lambda t: tf.reduce_max(t, axis=-1, keepdims=True))(x)
    concat = layers.Concatenate()([avg_pool, max_pool])
    attn = layers.Conv2D(1, 7, padding="same", activation="sigmoid")(concat)
    return layers.Multiply()([x, attn])


def dual_attention(x):
    return spatial_attention(channel_attention(x))


class MultiHeadSelfAttention(layers.Layer):
    """
    Global multi-head self-attention over flattened spatial tokens.

    Applied only on the coarsest (¼-resolution) branch, where the token count is small,
    so the quadratic cost stays affordable while giving every pixel a global receptive field.
    """

    def __init__(self, channels: int, num_heads: int = 4, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.num_heads = num_heads
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=channels // num_heads)
        self.norm = layers.LayerNormalization()
        self.proj = layers.Conv2D(channels, 1)

    def call(self, x):
        b = tf.shape(x)[0]
        h = tf.shape(x)[1]
        w = tf.shape(x)[2]
        tokens = tf.reshape(x, [b, h * w, self.channels])
        tokens = self.norm(tokens)
        attended = self.attn(tokens, tokens)
        attended = tf.reshape(attended, [b, h, w, self.channels])
        return x + self.proj(attended)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"channels": self.channels, "num_heads": self.num_heads})
        return cfg


# --------------------------------------------------------------------------- #
# MIRNet building blocks
# --------------------------------------------------------------------------- #
def conv(x, filters, k=3):
    return layers.Conv2D(filters, k, padding="same")(x)


def selective_kernel_fusion(inputs, filters):
    """Selective Kernel Feature Fusion: learn per-channel weights to merge streams."""
    summed = layers.Add()(inputs)
    s = layers.GlobalAveragePooling2D(keepdims=True)(summed)
    z = layers.Conv2D(max(filters // 8, 4), 1, activation="relu")(s)
    scores = [layers.Conv2D(filters, 1)(z) for _ in inputs]
    scores = layers.Softmax(axis=-1)(layers.Concatenate(axis=-1)(
        [layers.Reshape((1, 1, filters, 1))(sc) for sc in scores]))
    weighted = []
    for i, feat in enumerate(inputs):
        wi = layers.Lambda(lambda t, idx=i: t[..., idx])(scores)
        weighted.append(layers.Multiply()([feat, wi]))
    return layers.Add()(weighted)


class ResizeLike(layers.Layer):
    """Bilinear-resize inputs[0] to the spatial size of inputs[1] (works with dynamic H/W)."""

    def call(self, inputs):
        src, ref = inputs
        return tf.image.resize(src, tf.shape(ref)[1:3], method="bilinear")


def multi_scale_residual_block(x, filters, use_attention=False):
    """Three parallel resolution streams fused with selective-kernel fusion."""
    # scale 0 (full res)
    s0 = layers.Activation("relu")(conv(x, filters))
    s0 = dual_attention(conv(s0, filters))

    # scale 1 (½ res)
    d1 = layers.AveragePooling2D(pool_size=2)(x)
    s1 = layers.Activation("relu")(conv(d1, filters))
    s1 = dual_attention(conv(s1, filters))
    s1 = ResizeLike()([s1, x])

    # scale 2 (¼ res) — self-attention lives here
    d2 = layers.AveragePooling2D(pool_size=4)(x)
    s2 = layers.Activation("relu")(conv(d2, filters))
    if use_attention:
        s2 = MultiHeadSelfAttention(filters)(s2)
    s2 = dual_attention(conv(s2, filters))
    s2 = ResizeLike()([s2, x])

    fused = selective_kernel_fusion([s0, s1, s2], filters)
    return layers.Add()([x, conv(fused, filters)])


def recursive_residual_group(x, filters, num_msrb, use_attention):
    feat = x
    for i in range(num_msrb):
        feat = multi_scale_residual_block(feat, filters, use_attention=(use_attention and i == 0))
    feat = conv(feat, filters)
    return layers.Add()([x, feat])


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
def build_model(filters: int = 64, num_rrg: int = 3, num_msrb: int = 2,
                input_shape=(None, None, 3)) -> Model:
    inp = layers.Input(shape=input_shape, name="low_light")
    x = conv(inp, filters)
    for g in range(num_rrg):
        # enable global self-attention in the deeper groups only
        x = recursive_residual_group(x, filters, num_msrb, use_attention=(g >= num_rrg - 2))
    x = conv(x, 3)
    out = layers.Add(name="enhanced")([inp, x])  # global residual: predict the correction
    return Model(inp, out, name="SelfAttentionMIRNet")


if __name__ == "__main__":
    model = build_model()
    model.summary()
