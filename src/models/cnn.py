from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout


def build_cnn(input_shape=(28,28,1), filters=32, kernel_size=(3,3), dropout_rate=0.25):

    model = Sequential([
        Conv2D(filters, kernel_size, activation='relu', input_shape=input_shape),
        MaxPooling2D((2,2)),
        Dropout(dropout_rate),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    return model