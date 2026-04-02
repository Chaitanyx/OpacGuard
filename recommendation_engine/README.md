# Recommendation Engine

This folder provides personalized, valid credit-score improvement recommendations.

How it works:
- Takes the consumer input (same raw fields used by the prediction form).
- Creates realistic "what-if" profile improvements (for example reducing amount or increasing savings strength).
- Re-runs the trained model on each improved scenario.
- Returns the best actions ranked by estimated score points gained.

Main API:
- `generate_recommendations(raw_input, pipeline, top_k=5)` in `engine.py`

Output includes:
- `title` and `details` for each recommendation.
- `estimated_points_gain` (credit score points).
- `new_score` and `new_bad_probability`.
- `changes` showing before/after values used in the simulation.

This is a practical recommendation strategy and does not require retraining a separate recommendation model.