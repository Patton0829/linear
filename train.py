"""Train an SGD logistic classifier on downsampled time-frequency images."""

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from artifacts import publish_model
from common import run_training


IMAGE_SIZE = 24


def extract_features(pixels):
    return pixels.reshape(len(pixels), -1)


def train(dataset, epochs, seed, output):
    features = extract_features(dataset.pixels)
    training = dataset.training
    labels = np.arange(len(dataset.classes))
    model = SGDClassifier(
        loss="log_loss",
        alpha=0.001,
        learning_rate="constant",
        eta0=0.003,
        random_state=seed,
    )
    with threadpool_limits(limits=2):
        scaler = StandardScaler().fit(features[training])
        features = scaler.transform(features)
        fitted_features = features[training]
        fitted_labels = dataset.truth[training]
        for _ in range(epochs):
            model.partial_fit(fitted_features, fitted_labels, classes=labels)
            probabilities = model.predict_proba(features)
            output.log_probabilities(dataset, probabilities)
        publish_model(output.artifact_root, "linear", dataset.classes, dataset.labels,
                      lambda path: joblib.dump({"scaler": scaler, "estimator": model}, path, compress=3))
    return probabilities


if __name__ == "__main__":
    run_training("linear", IMAGE_SIZE, train)
