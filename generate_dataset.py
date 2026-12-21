import numpy as np
import pandas as pd


def create_dataset(output_path: str = "student_performance.csv", n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    hours_studied = np.round(rng.uniform(1.0, 10.0, n_samples), 1)
    attendance = np.round(rng.uniform(50.0, 100.0, n_samples), 1)
    previous_scores = np.round(rng.uniform(40.0, 98.0, n_samples), 1)
    sleep_hours = np.round(rng.uniform(4.0, 9.5, n_samples), 1)
    tutoring_sessions = rng.integers(0, 6, n_samples)

    extracurricular = rng.choice(["Yes", "No"], size=n_samples, p=[0.45, 0.55])
    parental_support = rng.choice(["Low", "Medium", "High"], size=n_samples, p=[0.25, 0.45, 0.30])
    internet_access = rng.choice(["Yes", "No"], size=n_samples, p=[0.82, 0.18])

    # Realistic score formula with non-linear sleep effect and random noise
    support_bonus = np.where(parental_support == "High", 4.5, np.where(parental_support == "Medium", 2.0, 0.0))
    extra_bonus = np.where(extracurricular == "Yes", 1.5, 0.0)
    internet_bonus = np.where(internet_access == "Yes", 2.0, 0.0)
    sleep_effect = -1.2 * ((sleep_hours - 7.5) ** 2) + 3.0  # Optimal around 7.5 hours

    raw_score = (
        12.0
        + 3.2 * hours_studied
        + 0.25 * attendance
        + 0.42 * previous_scores
        + 1.3 * tutoring_sessions
        + sleep_effect
        + support_bonus
        + extra_bonus
        + internet_bonus
        + rng.normal(0, 3.2, n_samples)
    )

    exam_score = np.round(np.clip(raw_score, 0, 100), 1)

    df = pd.DataFrame({
        "Hours_Studied": hours_studied,
        "Attendance": attendance,
        "Previous_Scores": previous_scores,
        "Sleep_Hours": sleep_hours,
        "Tutoring_Sessions": tutoring_sessions,
        "Extracurricular_Activities": extracurricular,
        "Parental_Support": parental_support,
        "Internet_Access": internet_access,
        "Exam_Score": exam_score,
    })

    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    create_dataset()