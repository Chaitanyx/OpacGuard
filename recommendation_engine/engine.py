from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


RAW_COLS = [
    "Status_of_existing_checking_account",
    "Duration_in_month",
    "Credit_history",
    "Purpose",
    "Credit_amount",
    "Savings_account/bonds",
    "Present_employment_since",
    "Personal_status_and_sex",
    "Other_debtors/guarantors",
    "Property",
    "Age_in_years",
    "Other_installment_plans",
    "Housing",
    "Job",
]


def _to_final_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    df["Duration_in_month"] = pd.to_numeric(df["Duration_in_month"], errors="coerce")
    df["Credit_amount"] = pd.to_numeric(df["Credit_amount"], errors="coerce")
    df["Age_in_years"] = pd.to_numeric(df["Age_in_years"], errors="coerce")

    df["credit_per_month"] = df["Credit_amount"] / df["Duration_in_month"].replace(0, np.nan)
    df["credit_to_age"] = df["Credit_amount"] / df["Age_in_years"].replace(0, np.nan)
    df["log_credit_amount"] = np.log1p(df["Credit_amount"].clip(lower=0))
    df["log_duration_in_month"] = np.log1p(df["Duration_in_month"].clip(lower=0))

    def _age_bin(age: Any) -> str:
        if pd.isna(age):
            return np.nan
        age = float(age)
        if age < 26:
            return "18-25"
        if age < 36:
            return "26-35"
        if age < 46:
            return "36-45"
        if age < 56:
            return "46-55"
        if age < 66:
            return "56-65"
        return "65+"

    df["age_bin"] = df["Age_in_years"].apply(_age_bin)

    final_cols = [
        "Status_of_existing_checking_account",
        "Duration_in_month",
        "Credit_history",
        "Purpose",
        "Credit_amount",
        "Savings_account/bonds",
        "Present_employment_since",
        "Personal_status_and_sex",
        "Other_debtors/guarantors",
        "Property",
        "Age_in_years",
        "Other_installment_plans",
        "Housing",
        "Job",
        "credit_per_month",
        "credit_to_age",
        "log_credit_amount",
        "log_duration_in_month",
        "age_bin",
    ]
    for c in final_cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[final_cols]


def _probability_to_credit_score(prob_bad: float) -> int:
    score = int(round(850 - (550 * prob_bad)))
    return max(300, min(850, score))


@dataclass
class Action:
    key: str
    title: str
    details: str


def _ordered_upgrade(current: str, ordering: List[str]) -> str | None:
    if current not in ordering:
        return None
    idx = ordering.index(current)
    if idx >= len(ordering) - 1:
        return None
    return ordering[min(idx + 1, len(ordering) - 1)]


def _candidate_variants(base_row: Dict[str, Any]) -> List[Tuple[Action, Dict[str, Any]]]:
    variants: List[Tuple[Action, Dict[str, Any]]] = []

    def add_variant(action: Action, updates: Dict[str, Any]) -> None:
        nxt = dict(base_row)
        nxt.update(updates)
        variants.append((action, nxt))

    amount = float(base_row.get("Credit_amount", 0) or 0)
    duration = float(base_row.get("Duration_in_month", 0) or 0)

    for pct in (0.10, 0.20, 0.30):
        new_amount = int(max(250, round(amount * (1.0 - pct))))
        if new_amount < amount:
            add_variant(
                Action(
                    key=f"reduce_amount_{int(pct*100)}",
                    title=f"Reduce requested amount by {int(pct*100)}%",
                    details="A smaller loan amount lowers repayment pressure and usually improves approval odds.",
                ),
                {"Credit_amount": new_amount},
            )

    for months_cut in (6, 12):
        new_duration = int(max(4, round(duration - months_cut)))
        if new_duration < duration:
            add_variant(
                Action(
                    key=f"shorten_term_{months_cut}",
                    title=f"Shorten loan duration by {months_cut} months",
                    details="A shorter duration can lower long-term uncertainty for lenders.",
                ),
                {"Duration_in_month": new_duration},
            )

    upgraded_savings = _ordered_upgrade(
        str(base_row.get("Savings_account/bonds", "")),
        ["A65", "A61", "A62", "A63", "A64"],
    )
    if upgraded_savings is not None:
        add_variant(
            Action(
                key="upgrade_savings",
                title="Increase savings account strength",
                details="Building savings reserves is a strong positive signal of repayment stability.",
            ),
            {"Savings_account/bonds": upgraded_savings},
        )

    upgraded_checking = _ordered_upgrade(
        str(base_row.get("Status_of_existing_checking_account", "")),
        ["A11", "A12", "A13"],
    )
    if upgraded_checking is not None:
        add_variant(
            Action(
                key="upgrade_checking",
                title="Improve checking account status",
                details="Maintaining a healthier checking balance can reduce perceived default risk.",
            ),
            {"Status_of_existing_checking_account": upgraded_checking},
        )

    upgraded_emp = _ordered_upgrade(
        str(base_row.get("Present_employment_since", "")),
        ["A71", "A72", "A73", "A74", "A75"],
    )
    if upgraded_emp is not None:
        add_variant(
            Action(
                key="stabilize_employment",
                title="Increase employment stability",
                details="A longer, stable employment history often improves creditworthiness.",
            ),
            {"Present_employment_since": upgraded_emp},
        )

    if str(base_row.get("Other_debtors/guarantors", "")) == "A101":
        add_variant(
            Action(
                key="add_guarantor",
                title="Add a guarantor or co-applicant",
                details="A guarantor/co-applicant can reduce lender exposure on the application.",
            ),
            {"Other_debtors/guarantors": "A103"},
        )

    if str(base_row.get("Other_installment_plans", "")) != "A143":
        add_variant(
            Action(
                key="simplify_installments",
                title="Reduce external installment commitments",
                details="Fewer parallel installment obligations can improve affordability metrics.",
            ),
            {"Other_installment_plans": "A143"},
        )

    return variants


def _predict_prob_bad(pipeline: Any, df_final: pd.DataFrame) -> float:
    if hasattr(pipeline, "predict_proba"):
        return float(pipeline.predict_proba(df_final)[0][1])

    if hasattr(pipeline, "named_steps"):
        pre = pipeline.named_steps.get("pre") or pipeline.named_steps.get("preprocessor")
        clf = pipeline.named_steps.get("clf") or pipeline.named_steps.get("classifier")
        if pre is not None and clf is not None:
            xt = pre.transform(df_final)
            return float(clf.predict_proba(xt)[0][1])

    raise RuntimeError("Unable to compute predict_proba from the provided pipeline.")


def generate_recommendations(raw_input: Dict[str, Any] | pd.Series, pipeline: Any, top_k: int = 5) -> List[Dict[str, Any]]:
    if isinstance(raw_input, pd.Series):
        base_row = raw_input.to_dict()
    else:
        base_row = dict(raw_input)

    for c in RAW_COLS:
        if c not in base_row:
            raise ValueError(f"Missing required field in raw_input: {c}")

    base_df_final = _to_final_features(pd.DataFrame([base_row]))
    base_prob = _predict_prob_bad(pipeline, base_df_final)
    base_score = _probability_to_credit_score(base_prob)

    scored: List[Dict[str, Any]] = []
    for action, variant in _candidate_variants(base_row):
        variant_df_final = _to_final_features(pd.DataFrame([variant]))
        var_prob = _predict_prob_bad(pipeline, variant_df_final)
        var_score = _probability_to_credit_score(var_prob)
        gain = int(var_score - base_score)
        if gain <= 0:
            continue

        changed = {
            k: {"from": base_row.get(k), "to": variant.get(k)}
            for k in variant.keys()
            if base_row.get(k) != variant.get(k)
        }

        scored.append(
            {
                "action_key": action.key,
                "title": action.title,
                "details": action.details,
                "estimated_points_gain": gain,
                "new_score": var_score,
                "new_bad_probability": round(var_prob, 4),
                "changes": changed,
            }
        )

    scored.sort(key=lambda x: (x["estimated_points_gain"], -x["new_bad_probability"]), reverse=True)
    return scored[: max(1, int(top_k))]
