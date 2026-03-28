from src.models.mlp import build_mlp
from src.data.preprocess import normalize_data
from tensorflow.keras.datasets import mnist


def train_mlp():

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train, x_test = normalize_data(x_train, x_test)

    model = build_mlp()

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(x_train, y_train, epochs=5, batch_size=32)

    loss, acc = model.evaluate(x_test, y_test)

    print("Test accuracy:", acc)

    model.save("outputs/models/mlp.h5")


if __name__ == "__main__":
    train_mlp()