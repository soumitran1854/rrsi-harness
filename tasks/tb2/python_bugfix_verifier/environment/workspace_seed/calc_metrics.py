def compute_rates(successes: int, total: int) -> dict:
    # Bug: crashes when total == 0
    return {'rate': round(successes / total, 4)}
