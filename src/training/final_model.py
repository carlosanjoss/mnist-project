import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.models.cnn import build_cnn
from src.data.preprocess import normalize_data, reshape_for_cnn
from tensorflow.keras.datasets import mnist
from tensorflow.keras.callbacks import EarlyStopping


def train_best_model():

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train, x_test = normalize_data(x_train, x_test)
    x_train, x_test = reshape_for_cnn(x_train, x_test)

    model = build_cnn(filters=64, dropout_rate=0.25)

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=2,
        restore_best_weights=True
    )

    history = model.fit(
        x_train, y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    loss, acc = model.evaluate(x_test, y_test)

    print("Final accuracy:", acc)

    os.makedirs("outputs/models", exist_ok=True)
    model.save("outputs/models/best_model.keras")

    return history


if __name__ == "__main__":
    history = train_best_model()