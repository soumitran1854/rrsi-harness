def compute_rates(events):
    valid = [x for x in events if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return round(sum(valid) / len(valid), 2) if valid else 0.0
