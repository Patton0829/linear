"""Diagnose PNG test images using a saved SGD logistic model."""

import joblib
from threadpoolctl import threadpool_limits

from artifacts import run_prediction
from common import load_validation
from train import IMAGE_SIZE, extract_features


def load_predictor(model_path):
    model = joblib.load(model_path)

    def predict(pixels):
        with threadpool_limits(limits=2):
            features = model["scaler"].transform(extract_features(pixels))
            return model["estimator"].predict_proba(features)

    return predict


if __name__ == "__main__":
    run_prediction("linear", IMAGE_SIZE, load_predictor, load_validation)
