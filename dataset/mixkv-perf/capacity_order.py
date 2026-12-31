"""Reorder a fixed offline queue while preserving each prompt's KV mode."""


def balanced_order(count, high_per_group=1):
    if count <= 0 or count % 4:
        raise ValueError("Balanced queues require a multiple of four requests")
    high = count // 4
    if high_per_group <= 0 or high_per_group > high:
        raise ValueError("Group width exceeds available BF16 rows")
    order = []
    for start in range(0, high, high_per_group):
        end = min(high, start + high_per_group)
        order.extend(range(start, end))
        order.extend(range(high + 3 * start, high + 3 * end))
    return order


def generate_ordered(engine, prompts, params, balanced):
    if len(prompts) != len(params):
        raise ValueError("Mismatched requests and parameters")
    if not balanced:
        return engine.generate(prompts, params, use_tqdm=False)
    order = balanced_order(len(prompts), balanced)
    outputs = engine.generate(
        [prompts[i] for i in order], [params[i] for i in order], use_tqdm=False
    )
    original = [None] * len(order)
    for i, output in zip(order, outputs, strict=True):
        original[i] = output
    return original


def rotate_prompts(prompts, shift):
    """Move prompts only. Keep precision attached to queue positions."""
    if not 0 <= shift < len(prompts):
        raise ValueError("Invalid prompt shift")
    return prompts[shift:] + prompts[:shift] if shift else prompts
