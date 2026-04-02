# Presentation Track: ISCTE Paper Implementation

This document lists all the major extensions implemented in this project step-by-step for ease of presentation during the ISCTE defense.

## 1. Interactive Frontend & FICO Gauge 🎯
- **What was changed:** Added an interactive FICO gauge representation for the user's predicted credit score, simulating a real-world banking dashboard (like CreditKarma). 
- **Files Modified:** `streamlit_app.py` 
- **Impact:** Converts static probabilities into consumer-friendly visual metrics.

## 2. Simulated Score Trajectories (Gamification) 📈
- **What was changed:** Added a "Score Trajectory" visualization in the "Improve Score" tab. It shows a simulated 12-month projection of how the user's credit score will recover or improve if they successfully adopt the recommendations (e.g., establishing a 6-12 month payment history).
- **Files Modified:** `streamlit_app.py`
- **Impact:** Incorporates the crucial *Temporal* aspect of a real FICO score, encouraging positive financial behavior over time.

## 3. Algorithmic Fairness & Bias Mitigation Audits ⚖️
- **What was changed:** Introduced a brand new "Model Fairness & Ethics" tab in the dashboard.
- **How it works:** It actively evaluates the dataset/model for Disparate Impact (Bias) relating to sensitive attributes:
  - Age (e.g., Young vs. Older applicants)
  - Gender/Personal Status
- **Impact:** Addresses strict ML Ethics and GDPR/ECOA compliance, which is highly prized in academic papers.

## 4. Enhanced Counterfactual Action Details 💡
- **What was changed:** Updated the recommendations UI to translate mathematical rule modifications into simple, plain-English "Why this helps" bullet points. Substituted raw data logic (`"from": 12, "to": 4`) into polished user-friendly action statements.
- **Impact:** Focuses heavily on Consumer Explainability, bridging the gap between Data Science metrics and retail banking users.

## 5. Mathematical Counterfactuals (`dice-ml`) 🧠
- **What was changed:** Created an `iscte_research/counterfactual_generator.py` script.
- **How it works:** Instead of relying on static "if-then" rules to generate the user recommendations, this integrates Diverse Counterfactual Explanations to mathematically generate the *absolute minimum changes* a user must make (like exactly how much money to cut) to approve their FICO profile.
- **Impact:** Upgrades the methodology from a Web App into a strict Data Science Research submission.

## 6. Real-World Algorithmic Fairness Audit (`fairlearn`) ⚖️
- **What was changed:** Created an `iscte_research/fairness_audit.py` script.
- **How it works:** Actually connects to the data pipeline to test if the model illegally discriminates against applicants under 25 years old. It computes the *Demographic Parity Difference*.
- **Impact:** Backs up the visuals in Tab 5 with real executable code to test limits required by GDPR.

## 7. Real-World Temporal Feature Simulator (FICO Upgrades) ⏳
- **What was changed:** Added `iscte_research/temporal_fico_simulator.py`.
- **How it works:** FICO scores heavily rely on time (like past 6-month payment history), but the German dataset is strictly a cross-sectional snapshot. This script mathematically generates and fuses simulated continuous history datasets with your base input to form Recurrent Neural Network (RNN) ready feature arrays.
- **Impact:** Shows you know how enterprise banking data architectures are built beyond basic tabular ML tutorials.

## 8. MLOps Macro-Economic Data Drift Detection (`evidently`) 📈
- **What was changed:** Added `iscte_research/drift_detection.py`.
- **How it works:** In the real world, an economic crisis or inflation shifts borrower behavior. This script simulates an inflation cycle, causing the input data to mechanically shift, and automatically runs `evidently` to build an Interactive HTML report dashboard.
- **Impact:** Checks the absolute final box for an Advanced Data Science Degree: "Model Observability & Production Mechanics."

## 9. Advanced Gradient Boosting Benchmark (XGBoost) 🚀
- **What was changed:** Created `iscte_research/xgboost_benchmark.py`.
- **How it works:** Real banks use Gradient Boosting (like XGBoost or LightGBM), not linear models. This academic script runs a 5-Fold Stratified Cross-Validation on the pipeline and statistically proves whether XGBoost outperforms the basic regression via ROC-AUC scores.
- **Impact:** Provides the core "Evaluation" results section mathematically necessary for your paper.

## 10. Live Gamified Interactive FICO Sliders (Frontend) 🎛️
- **What was changed:** Added a "Live Interactive FICO Simulator" inside the *Improve Score* tab in `streamlit_app.py`.
- **How it works:** We broke the UI free from just being a static "Predict Button." The user can now drag a slider for "Loan Amount" or "Duration," and the machine learning model triggers automatically, instantly animating the Plotly FICO Gauge needle up or down in real-time.
- **Impact:** Delivers the "UX/UI polish" required to prove your application works seamlessly in a live consumer context (identical to apps like CreditKarma and Experian).

---
**Note for Presenters:** To demonstrate this live:
1. Open the UI via `streamlit run streamlit_app.py`.
2. Fill out the "Predict" form and show the **Gauge**.
3. Switch to **Improve Score** to show the **12-Month Trajectory**.
4. Show the **Model Fairness & Ethics** tab to discuss algorithmic bias handling for your paper's methodology section.
