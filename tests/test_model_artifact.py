import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import model_artifact


def test_load_model_artifact_prefers_canonical_path(tmp_path, monkeypatch):
    canonical_path = tmp_path / "backend_credit_model.pkl"
    legacy_path = tmp_path / "credit_model.pkl"

    joblib.dump({"source": "canonical"}, canonical_path)
    joblib.dump({"source": "legacy"}, legacy_path)

    monkeypatch.setattr(model_artifact, "get_model_candidates", lambda: [canonical_path, legacy_path])

    model, used_path = model_artifact.load_model_artifact()

    assert model["source"] == "canonical"
    assert used_path == str(canonical_path)


def test_get_column_transformer_unwraps_nested_pipeline():
    transformer = ColumnTransformer([
        ("num", StandardScaler(), ["value"]),
    ])
    pipeline = Pipeline([
        ("preprocessor", Pipeline([
            ("preprocessor", transformer),
        ])),
        ("clf", LogisticRegression()),
    ])

    preprocessor, classifier, _ = model_artifact.find_pipeline_steps(pipeline)

    assert preprocessor is not None
    assert classifier is pipeline.named_steps["clf"]
    assert model_artifact.get_column_transformer(preprocessor) is transformer