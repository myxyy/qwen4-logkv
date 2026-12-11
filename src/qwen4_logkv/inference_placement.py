"""Device parsing and contiguous layer placement, without importing torch."""


def parse_devices(value):
    result = []
    for item in value.split(','):
        item = item.strip()
        if item.isdecimal():
            item = 'cuda:' + str(int(item))
        elif item == 'cuda':
            item = 'cuda:0'
        elif item.startswith('cuda:') and item[5:].isdecimal():
            item = 'cuda:' + str(int(item[5:]))
        elif item != 'cpu':
            raise ValueError('device must be cpu, cuda:N, or comma-separated GPU indices (e.g. 0,1,2)')
        result.append(item)
    if len(set(result)) != len(result) or ('cpu' in result and len(result) != 1):
        raise ValueError('devices must be distinct GPUs, or a single cpu')
    return result


def plan_layers(dense_bytes, expert_bytes, capacities, *, front_bytes=0, tail_bytes=0,
                cache_bytes=0, policy='auto'):
    """Minimize offloaded expert bytes, then balance a contiguous partition.

    Capacities already exclude runtime headroom. An offloaded segment reserves
    its own bounded expert cache. Never silently use a device outside this list.
    """
    n, count = len(dense_bytes), len(capacities)
    if (policy not in ('auto', 'resident', 'offload') or len(expert_bytes) != n
            or not 1 <= count <= n or any(c <= 0 for c in capacities)
            or any(v < 0 for v in [*dense_bytes, *expert_bytes, front_bytes, tail_bytes, cache_bytes])):
        raise ValueError('Invalid layer placement inputs or insufficient device memory')

    def segment(device, start, end):
        base = sum(dense_bytes[start:end]) + (front_bytes if device == 0 else 0)
        base += tail_bytes if device == count - 1 else 0
        all_experts = sum(expert_bytes[start:end])
        capacity = capacities[device]
        if policy != 'offload' and base + all_experts <= capacity:
            resident, cached = list(range(start, end)), 0
        elif policy == 'resident' or base + cache_bytes > capacity:
            return None
        else:
            resident, cached = [], cache_bytes
            remaining = capacity - base - cached
            if policy == 'auto':
                for index in sorted(range(start, end), key=lambda i: (expert_bytes[i], i)):
                    if expert_bytes[index] <= remaining:
                        resident.append(index)
                        remaining -= expert_bytes[index]
        used_experts = sum(expert_bytes[i] for i in resident)
        used = base + used_experts + cached
        return {'start': start, 'end': end, 'resident_layers': sorted(resident),
                'weight_bytes': base + used_experts, 'cache_bytes': cached,
                'budget_bytes': capacity, 'used_bytes': used,
                'offloaded_bytes': all_experts - used_experts}

    # DP state: number of devices used and prefix of layers placed.
    previous = {0: ((0, 0., 0.), [])}
    for device in range(count):
        current = {}
        for start, (score, parts) in previous.items():
            for end in range(start + 1, n - (count - device - 1) + 1):
                part = segment(device, start, end)
                if part is None:
                    continue
                fraction = part['used_bytes'] / capacities[device]
                candidate = (score[0] + part['offloaded_bytes'], max(score[1], fraction),
                             score[2] + fraction * fraction)
                if end not in current or candidate < current[end][0]:
                    current[end] = (candidate, parts + [part])
        previous = current
    if n not in previous:
        raise ValueError('Model does not fit the selected GPU budgets. Add GPUs, use bfloat16, '
                         'or allow expert offload (--expert-placement auto).')
    parts = previous[n][1]
    return {'segments': parts, 'layer_devices': [i for i, p in enumerate(parts)
        for _ in range(p['start'], p['end'])],
        'resident_layers': [layer for p in parts for layer in p['resident_layers']]}
