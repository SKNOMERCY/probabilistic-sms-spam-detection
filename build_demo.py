"""Build a network-free, single-file model explorer from the coursework split."""
import json
from pathlib import Path

import pandas as pd

from sms_spam_detection import train_and_evaluate

ROOT = Path(__file__).resolve().parent


def demo_data(fit):
    model = fit["model"]
    ham, spam = (list(model.classes_).index(label) for label in (0, 1))
    weights = model.feature_log_prob_[spam] - model.feature_log_prob_[ham]
    terms = fit["vectorizer"].get_feature_names_out()
    # Keep held-out text out of the demo. Only scores and labels are needed.
    errors = fit["errors"]
    return {
        "bias": float(model.class_log_prior_[spam] - model.class_log_prior_[ham]),
        "terms": dict(zip(terms, weights.tolist())),
        "holdout": list(zip(errors["P(Spam)"].tolist(), errors["actual"].tolist())),
    }


def build():
    data = pd.read_csv(ROOT / "data/cleaned_dataset.csv", keep_default_na=False)
    payload = demo_data(train_and_evaluate(data))
    template = (ROOT / "demo.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    destination = ROOT / "sms-explorer.html"
    destination.write_text(template.replace("/* MODEL_DATA */ null", encoded), encoding="utf-8")
    print(f"Open {destination} in your browser.")


if __name__ == "__main__":
    build()
