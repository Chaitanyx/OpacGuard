from pathlib import Path

import joblib


MODEL_FILENAME = "credit_model.pkl"
PROJECT_ROOT = Path(__file__).resolve().parent
CANONICAL_MODEL_PATH = PROJECT_ROOT / "backend" / MODEL_FILENAME
LEGACY_MODEL_PATH = PROJECT_ROOT / MODEL_FILENAME


def get_model_candidates():
    return [CANONICAL_MODEL_PATH, LEGACY_MODEL_PATH]


def get_canonical_model_path():
    return CANONICAL_MODEL_PATH


def load_model_artifact(candidates=None):
    checked_paths = [Path(path) for path in (candidates or get_model_candidates())]
    last_error = None

    for path in checked_paths:
        if not path.exists():
            continue
        try:
            return joblib.load(path), str(path)
        except Exception as exc:
            last_error = (path, exc)

    if last_error is not None:
        path, exc = last_error
        raise RuntimeError(
            "Failed to load model pipeline from "
            f"{path}. Retrain the pipeline in the current environment with "
            "python backend/train_model.py --skip-tuning. "
            f"Original error: {exc}"
        ) from exc

    checked = ", ".join(str(path) for path in checked_paths)
    raise FileNotFoundError(
        "Model pipeline not found. Checked: "
        f"{checked}. Generate it with python backend/train_model.py --skip-tuning."
    )


def find_pipeline_steps(pipeline):
    preprocessor = None
    classifier = None

    if hasattr(pipeline, "named_steps"):
        if "pre" in pipeline.named_steps:
            preprocessor = pipeline.named_steps["pre"]
        if "preprocessor" in pipeline.named_steps:
            preprocessor = pipeline.named_steps["preprocessor"]
        if preprocessor is None:
            for step in pipeline.named_steps.values():
                if hasattr(step, "transform") and not hasattr(step, "predict"):
                    preprocessor = step
                    break

        if "clf" in pipeline.named_steps:
            classifier = pipeline.named_steps["clf"]
        elif "classifier" in pipeline.named_steps:
            classifier = pipeline.named_steps["classifier"]
        else:
            for step in pipeline.named_steps.values():
                if hasattr(step, "predict_proba") or hasattr(step, "predict"):
                    classifier = step
                    break
    else:
        if hasattr(pipeline, "transform") and not hasattr(pipeline, "predict"):
            preprocessor = pipeline
        if hasattr(pipeline, "predict_proba") or hasattr(pipeline, "predict"):
            classifier = pipeline

    return preprocessor, classifier, pipeline


def get_column_transformer(preprocessor):
    if hasattr(preprocessor, "transformers") or hasattr(preprocessor, "transformers_"):
        return preprocessor

    if hasattr(preprocessor, "named_steps"):
        if "preprocessor" in preprocessor.named_steps:
            return preprocessor.named_steps["preprocessor"]
        for step in reversed(list(preprocessor.named_steps.values())):
            if hasattr(step, "transformers") or hasattr(step, "transformers_"):
                return step

    return preprocessor