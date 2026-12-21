"""Generate both toy CSVs from a fixed seed. No source dataset is read."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate():
    rng = np.random.default_rng(1234)
    features = [2063, 3015, 3020, 3023, 3043, 4020, 4021, 5017, 5019, 5023, 5029, 5041]
    labels = np.tile([101, 101, 101, 102, 103, 103, 104, 105, 105, 105, 105], 5)
    groups = np.where(labels == 101, 0, np.where(labels == 105, 2, 1))
    values = rng.normal(10, 2, (len(labels), len(features)))
    values[:, :4] += (groups[:, None] - 1) * np.array([1.5, -1, 1, -1.5])
    values[rng.random(values.shape) < .04] = np.nan
    frame = pd.DataFrame(values.round(3), columns=features)
    observed = frame.add_prefix("feature_")
    observed.insert(0, "asd_severity_code", np.array(["Mild ASD", "Moderate ASD", "Severe ASD"])[groups])
    frame.insert(0, "fold", np.repeat(np.arange(1, 6), 11))
    frame.insert(0, "true_label", labels)
    return frame, observed


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    data, observed = generate()
    data.to_csv(directory / "synthetic.csv", index=False, lineterminator="\n")
    observed.to_csv(directory / "synthetic_observations.csv", index=False, lineterminator="\n")
