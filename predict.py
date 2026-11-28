import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"


class BreastCancerPredictor:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

        with open(METADATA_PATH, "r") as file:
            self.metadata = json.load(file)

        self.feature_names = self.metadata["feature_names"]
        self.class_names = self.metadata["class_names"]

    def predict(self, features):

        if len(features) != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features."
            )

        input_df = pd.DataFrame(
            [features],
            columns=self.feature_names
        )

        prediction = self.model.predict(input_df)[0]

        probabilities = (
            self.model.predict_proba(input_df)[0]
        )

        return {
            "prediction": self.class_names[str(prediction)],
            "probabilities": {
                self.class_names[str(label)]: float(probability)
                for label, probability in zip(
                    self.model.classes_,
                    probabilities
                )
            }
        }


def main():

    predictor = BreastCancerPredictor()

    dataset = load_breast_cancer(as_frame=True)

    sample = dataset.data.iloc[0].tolist()
    actual = dataset.target.iloc[0]

    result = predictor.predict(sample)

    print("=" * 50)
    print("Breast Cancer Classification Demo")
    print("=" * 50)

    print("Model:", predictor.metadata["model_name"])
    print("Prediction:", result["prediction"])
    print("Actual:", predictor.class_names[str(actual)])

    print("\nEstimated Class Probabilities:")

    for label, probability in result["probabilities"].items():
        print(f"  {label}: {probability:.4%}")

    print("\nFor educational purposes only.")


if __name__ == "__main__":
    main()




        