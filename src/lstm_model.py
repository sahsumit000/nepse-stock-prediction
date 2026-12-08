"""
lstm_model.py
-------------
Defines the LSTM deep-learning architecture used to predict next-day
NEPSE closing price from a window of past days' features.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam


def build_lstm_model(input_shape, lstm_units=(64, 32), dropout_rate=0.2, learning_rate=0.001):
    """
    input_shape: (window_size, n_features)
    """
    model = Sequential()
    model.add(Input(shape=input_shape))

    model.add(LSTM(lstm_units[0], return_sequences=True))
    model.add(Dropout(dropout_rate))

    model.add(LSTM(lstm_units[1], return_sequences=False))
    model.add(Dropout(dropout_rate))

    model.add(Dense(16, activation="relu"))
    model.add(Dense(1))  # predicts scaled next-day closing price

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=["mae"],
    )
    return model
