"""Minimal executable example for both DA-SCP estimands."""

from fractions import Fraction

from da_scp import calibrate_path, calibrate_primary, prediction_set


# domain -> sample -> dependent call nonconformity scores
calibration_scores = [
    [[0.10, 0.40], [0.20]],
    [[0.30], [0.55, 0.50], [0.15]],
    [[0.35, 0.45]],
]

alpha = Fraction(1, 4)
primary = calibrate_primary(calibration_scores, alpha)
path = calibrate_path(calibration_scores, alpha)

print("primary threshold:", primary.threshold)
print("primary event:", primary.coverage_event)
print("path threshold:", path.threshold)
print("path event:", path.coverage_event)

# A toy locked score A(x, y) = abs(x - y), over a finite candidate label space.
labels = [0, 1, 2, 3]
print(
    "prediction set:",
    prediction_set(1.4, labels, lambda x, y: abs(x - y), primary.threshold),
)
