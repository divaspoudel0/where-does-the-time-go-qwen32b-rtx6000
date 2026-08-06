import math
import statistics


def quantile(sorted_values, q):
    if not sorted_values:
        return float("nan")
    index = (len(sorted_values) - 1) * q
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return sorted_values[lower]
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (index - lower)


def flag_indices(values, factor=3.0):
    if not values:
        return []
    median = statistics.median(values)
    threshold = factor * abs(median)
    return [index for index, value in enumerate(values) if value > threshold and value > median]


def summarize(values, factor=3.0):
    if not values:
        return {
            "n": 0, "median": "nan", "iqr": "nan", "min": "nan", "max": "nan",
            "n_flagged": 0, "n_non_suspect": 0, "median_non_suspect": "nan",
            "iqr_non_suspect": "nan", "max_non_suspect": "nan",
        }
    ordered = sorted(values)
    flagged = flag_indices(values, factor)
    non_suspect = sorted(value for index, value in enumerate(values) if index not in set(flagged))
    result = {
        "n": len(values),
        "median": statistics.median(values),
        "iqr": quantile(ordered, 0.75) - quantile(ordered, 0.25),
        "min": ordered[0],
        "max": ordered[-1],
        "n_flagged": len(flagged),
        "n_non_suspect": len(non_suspect),
        "median_non_suspect": statistics.median(non_suspect) if non_suspect else "nan",
        "iqr_non_suspect": quantile(non_suspect, 0.75) - quantile(non_suspect, 0.25) if non_suspect else "nan",
        "max_non_suspect": non_suspect[-1] if non_suspect else "nan",
    }
    return result
