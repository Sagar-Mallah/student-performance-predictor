"""Generates a synthetic student performance dataset (student_performance.csv).

The data is simulated, with realistic relationships between study habits and
final marks, so the ML model has real patterns to learn.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

study_hours = np.clip(rng.normal(4, 1.8, N), 0, 10).round(1)          # hours/day
attendance = np.clip(rng.normal(80, 12, N), 35, 100).round(1)          # percent
previous_marks = np.clip(rng.normal(65, 14, N), 20, 100).round(1)      # percent
sleep_hours = np.clip(rng.normal(7, 1.2, N), 3, 10).round(1)
assignments_done = np.clip(rng.normal(75, 18, N), 0, 100).round(1)     # percent
internet_access = rng.choice([0, 1], N, p=[0.15, 0.85])
extra_curricular = rng.choice([0, 1], N, p=[0.5, 0.5])
parental_support = rng.choice(["Low", "Medium", "High"], N, p=[0.2, 0.5, 0.3])
support_score = pd.Series(parental_support).map({"Low": 0, "Medium": 2, "High": 4}).values

final_marks = (
    -8
    + 4.2 * study_hours
    + 0.22 * attendance
    + 0.30 * previous_marks
    + 0.12 * assignments_done
    + 1.0 * np.minimum(sleep_hours, 8)
    + 2.0 * internet_access
    + 0.5 * extra_curricular
    + support_score
    + rng.normal(0, 4, N)
)
final_marks = np.clip(final_marks, 0, 100).round(1)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "previous_marks": previous_marks,
    "sleep_hours": sleep_hours,
    "assignments_done": assignments_done,
    "internet_access": internet_access,
    "extra_curricular": extra_curricular,
    "parental_support": parental_support,
    "final_marks": final_marks,
})
df.to_csv("student_performance.csv", index=False)
print(df.shape)
print(df.describe().round(2))
