"""Parse pasted 'score,label' rows."""
import numpy as np

MIN_ROWS, MAX_ROWS = 60, 20000


def parse_rows(text):
    scores, labels = [], []
    for i, line in enumerate(text.replace(";", ",").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = [x.strip() for x in line.replace("\t", ",").split(",") if x.strip() != ""]
        if len(parts) != 2:
            if i == 1:
                continue  # probably a header with other column names
            raise ValueError(f"Line {i}: expected two values, score and label.")
        try:
            s, y = float(parts[0]), float(parts[1])
        except ValueError:
            if i == 1:
                continue  # header row
            raise ValueError(f"Line {i}: score and label must be numbers.")
        if not 0.0 <= s <= 1.0 or s != s:
            raise ValueError(f"Line {i}: score must be a probability between 0 and 1.")
        if y not in (0.0, 1.0):
            raise ValueError(f"Line {i}: label must be 0 or 1.")
        scores.append(s); labels.append(y)
        if len(scores) > MAX_ROWS:
            raise ValueError(f"At most {MAX_ROWS:,} rows.")
    if len(scores) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} rows, found {len(scores)}.")
    y = np.array(labels)
    if y.min() == y.max():
        raise ValueError("Labels are all the same, so there is nothing to calibrate against.")
    return np.array(scores), y
