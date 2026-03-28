import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.models.cnn import build_cnn
from src.data.preprocess import normalize_data, reshape_for_cnn
from tensorflow.keras.datasets import mnist
import pandas as pd


def run_grid_search_cnn():

    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train, x_test = normalize_data(x_train, x_test)
    x_train, x_test = reshape_for_cnn(x_train, x_test)

    results = []

    filters_list = [32, 64]
    dropout_list = [0.25, 0.5]

    for filters in filters_list:
        for dropout in dropout_list:

            print(f"Testando: filters={filters}, dropout={dropout}")

            model = build_cnn(filters=filters, dropout_rate=dropout)

            model.compile(
                optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )

            model.fit(x_train, y_train, epochs=3, batch_size=32, verbose=0)

            loss, acc = model.evaluate(x_test, y_test, verbose=0)

            results.append({
                "filters": filters,
                "dropout": dropout,
                "accuracy": acc
            })

    df = pd.DataFrame(results)
    df.to_csv("outputs/metrics/grid_results_cnn.csv", index=False)

    print(df)


if __name__ == "__main__":
    run_grid_search_cnn()
    