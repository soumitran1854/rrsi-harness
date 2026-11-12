def compute_rates(successes: int, total: int) -> dict:
    return {"rate": round(successes / total, 4)}
