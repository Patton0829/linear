"""Train an SGD logistic classifier on downsampled time-frequency images."""

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import run_training


def train(dataset, epochs, seed, output):
    features = dataset.pixels.reshape(len(dataset.pixels), -1)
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
        joblib.dump({"scaler": scaler, "estimator": model}, output.directory / "model.joblib", compress=3)
    return probabilities


if __name__ == "__main__":
    run_training("linear", 24, train)
