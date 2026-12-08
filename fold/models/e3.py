"""E3: the ensemble attack of the conference version of this work.

Three branches read the same padded trace -- a fully connected network over the
flattened packets plus three whole-trace statistics, a 2-D CNN over the
(packet, feature) grid and a stack of GRUs over the packet sequence -- and their
outputs are concatenated.  The first layers of each branch are shared; the rest
of each branch and the classifier on top are built twice, once for the
monitored/background head and once for the website head.

The defaults reproduce the original architecture.  ``gru_units`` and
``cnn_pool`` exist for the ablation on the longer traces of the new collection:
the GRU stack is the slowest part of the model, and without pooling the dense
layer after the CNN grows linearly with the trace length.
"""
from typing import Sequence

from tensorflow import keras
from tensorflow.keras import layers

#: GRU widths, the shared ones first, and how many of them are shared.
GRU_UNITS = (512, 256, 128, 64, 64)
GRU_SHARED = 2


def _fcnn_shared(x):
    x = layers.BatchNormalization(name="fcnn_bn_input")(x)
    for i, units in enumerate((64, 128, 128), start=1):
        x = layers.Dense(units, activation="relu", name=f"fcnn_dense{i}")(x)
        x = layers.BatchNormalization(name=f"fcnn_bn{i}")(x)
        x = layers.Dropout(0.2, name=f"fcnn_dropout{i}")(x)
    return x


def _fcnn_head(x, prefix):
    x = layers.Dense(128, activation="relu", name=f"{prefix}_fcnn_dense4")(x)
    x = layers.BatchNormalization(name=f"{prefix}_fcnn_bn4")(x)
    x = layers.Dropout(0.2, name=f"{prefix}_fcnn_dropout4")(x)
    x = layers.Dense(128, activation="relu", name=f"{prefix}_fcnn_dense5")(x)
    x = layers.BatchNormalization(name=f"{prefix}_fcnn_bn5")(x)
    x = layers.Dropout(0.2, name=f"{prefix}_fcnn_dropout5")(x)
    x = layers.Dense(64, activation="relu", name=f"{prefix}_fcnn_dense6")(x)
    return layers.BatchNormalization(name=f"{prefix}_fcnn_bn6")(x)


def _cnn_shared(x, pool):
    for i, filters in enumerate((32, 128, 256), start=1):
        x = layers.Conv2D(filters, (2, 2), activation="relu", padding="same",
                          name=f"cnn_conv{i}")(x)
        if pool > 1:
            x = layers.MaxPooling2D((pool, 1), name=f"cnn_pool{i}")(x)
    return x


def _cnn_head(x, prefix):
    x = layers.Flatten(name=f"{prefix}_cnn_flat")(x)
    for i, units in enumerate((256, 128, 64), start=1):
        x = layers.Dense(units, activation="relu", name=f"{prefix}_cnn_dense{i}")(x)
    return x


def _gru(x, units, name, last):
    return layers.GRU(units, return_sequences=not last, name=name)(x)


def build_e3(sequence_length: int, num_features: int, num_classes: int, *,
             gru_units: Sequence[int] = GRU_UNITS, gru_shared: int = GRU_SHARED,
             cnn_pool: int = 1) -> keras.Model:
    """Inputs ``fcnn_input`` (batch, seq_len * num_features + 3), ``cnn_input``
    (batch, seq_len, num_features, 1) and ``gru_input`` (batch, seq_len,
    num_features); outputs ``binary_output`` and ``multi_output``."""
    if not 0 < gru_shared < len(gru_units):
        raise ValueError("gru_shared must leave at least one GRU layer to each head")

    fcnn_input = keras.Input(shape=(sequence_length * num_features + 3,), name="fcnn_input")
    cnn_input = keras.Input(shape=(sequence_length, num_features, 1), name="cnn_input")
    gru_input = keras.Input(shape=(sequence_length, num_features), name="gru_input")

    fcnn = _fcnn_shared(fcnn_input)
    cnn = _cnn_shared(cnn_input, cnn_pool)
    gru = gru_input
    for i, units in enumerate(gru_units[:gru_shared], start=1):
        gru = _gru(gru, units, f"gru_{i}", last=False)

    def head(prefix, units, activation, name):
        g = gru
        for i, u in enumerate(gru_units[gru_shared:], start=gru_shared + 1):
            g = _gru(g, u, f"{prefix}_gru_{i}", last=i == len(gru_units))
        g = layers.BatchNormalization(name=f"{prefix}_gru_bn")(g)

        x = layers.Concatenate(name=f"{prefix}_concat")(
            [_fcnn_head(fcnn, prefix), _cnn_head(cnn, prefix), g])
        x = layers.Dense(256, activation="relu", name=f"{prefix}_dense1")(x)
        x = layers.BatchNormalization(name=f"{prefix}_bn1")(x)
        x = layers.Dropout(0.3, name=f"{prefix}_dropout1")(x)
        x = layers.Dense(128, activation="relu", name=f"{prefix}_dense2")(x)
        x = layers.Dropout(0.2, name=f"{prefix}_dropout2")(x)
        return layers.Dense(units, activation=activation, name=name)(x)

    return keras.Model(
        inputs={"fcnn_input": fcnn_input, "cnn_input": cnn_input, "gru_input": gru_input},
        outputs={"binary_output": head("binary", 1, "sigmoid", "binary_output"),
                 "multi_output": head("multi", num_classes, "softmax", "multi_output")},
        name="e3")
