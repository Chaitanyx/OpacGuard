# Changes Summary

Date: 20 March 2026

## New Folder and Module
- Added a new folder: `recommendation_engine/`
- Added `recommendation_engine/engine.py` with a what-if recommendation engine.
- Added `recommendation_engine/__init__.py` to export `generate_recommendations`.
- Added `recommendation_engine/README.md` explaining usage and output fields.

## Recommendation Logic Added
- Implemented consumer-profile based recommendation generation.
- Simulates valid score-improvement scenarios:
  - Reduce requested loan amount (10%, 20%, 30%)
  - Shorten loan duration (6 or 12 months)
  - Improve savings account status
  - Improve checking account status
  - Improve employment stability
  - Add guarantor/co-applicant
  - Remove external installment commitments
- Re-runs the trained model for each scenario.
- Ranks actions by estimated credit score point gain.
- Returns top recommendations with:
  - action title and details
  - estimated points gain
  - projected score
  - projected bad-credit probability
  - changed fields (from/to)

## Streamlit App Integration
- Updated `streamlit_app.py` to import recommendation module safely.
- Added a new tab: `✅ Improve Score`.
- After prediction, recommendations are generated and stored in session state.
- New tab shows:
  - recommendation table (gain, projected score, projected probability)
  - detailed action descriptions
  - JSON field-level changes per recommendation
- Added fallback handling if recommendation module import fails.

## Advanced Machine Learning Integrations (ISCTE Paper Focus)
- **Counterfactual Generator (`iscte_research/counterfactual_generator.py`)**: Demonstrates the use of the `dice-ml` framework to mathematically compute the absolute minimum required data shifts (like precise loan amounts to abandon bad prediction scores), showing rigor past straightforward rules.
- **ALgorithmic Fairness Script (`iscte_research/fairness_audit.py`)**: Runs mathematical parity tests using Microsoft's `fairlearn` library to compute *Demographic Parity Differences* and check if the model violates legal age-discrimination restrictions.
- **Real-World Temporal Feature Simulator (`iscte_research/temporal_fico_simulator.py`)**: Mathematically simulates the real temporal factors of a FICO score (6-month payment history, credit utilization trend, months on file) and appends them to the historical data, proving an understanding of continuous vs cross-sectional ML data.
- **MLOps Data Drift Detection (`iscte_research/drift_detection.py`)**: Simulates a shift in the global economy (like higher inflation causing higher loan limits) and uses `evidently` to build an automated HTML visual report that detects the dataset shift, proving the software represents production-class Model Observability.
- Added advanced ML libraries (`dice-ml`, `fairlearn`, and `evidently`) as necessary installations.
