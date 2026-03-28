from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten


def build_mlp(input_shape=(28,28), neurons=128, dropout_rate=0.2):

    model = Sequential([
        Flatten(input_shape=input_shape),
        Dense(neurons, activation='relu'),
        Dropout(dropout_rate),
        Dense(10, activation='softmax')
    ])

    return model