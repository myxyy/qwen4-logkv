"""Deterministic recovery sampling with optional length and turn coverage."""
import random


def select_records(records, count, *, seed, max_tokens, length_buckets=None, balance_turns=False):
    candidates = [r for r in records if 2 <= r['tokens'] <= max_tokens]
    if not length_buckets:
        if balance_turns:
            raise ValueError('Turn balancing requires length buckets')
        random.Random(seed).shuffle(candidates)
        if len(candidates) < count:
            raise ValueError('Not enough records')
        return candidates[:count]
    bounds = list(length_buckets)
    if bounds != sorted(set(bounds)) or bounds[0] < 2 or bounds[-1] != max_tokens:
        raise ValueError('Length buckets must increase and end at max-tokens')
    if count < len(bounds):
        raise ValueError('Need at least one record per length bucket')
    result, lower = [], 1
    for index, upper in enumerate(bounds):
        bucket = [r for r in candidates if lower < r['tokens'] <= upper]
        random.Random(seed + index).shuffle(bucket)
        quota = count // len(bounds) + (index < count % len(bounds))
        if len(bucket) < quota:
            raise ValueError(f'Not enough records in length bucket ({lower}, {upper}]')
        if balance_turns:
            single = [r for r in bucket if r['turns'] == 1]
            multi = [r for r in bucket if r['turns'] >= 2]
            # Target half multi-turn; fill shortages from the other group.
            n_multi = min(len(multi), quota // 2)
            n_single = min(len(single), quota - n_multi)
            n_multi = quota - n_single
            chosen = single[:n_single] + multi[:n_multi]
            if len(chosen) != quota:
                raise ValueError('Invalid turn counts or insufficient records')
        else:
            chosen = bucket[:quota]
        result.extend(chosen)
        lower = upper
    return result
