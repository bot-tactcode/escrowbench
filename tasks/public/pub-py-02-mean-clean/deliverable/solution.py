def bounded_mean(values, lo, hi):
    kept = [v for v in values if lo <= v <= hi]
    if not kept:
        return 0
    return sum(kept) / len(kept)
