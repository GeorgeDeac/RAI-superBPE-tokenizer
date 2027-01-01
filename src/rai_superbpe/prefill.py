"""Optional deferred prefill for callers receiving an unfinished prompt in chunks."""


def plan_prefill(stream, delta, cached_tokens, *, defer=1, final=False):
    """Return (crop_to, input_ids) without precomputing the last open IDs.

    Use immediately after append. Apply the crop and prefill the returned IDs,
    then pass the actual cache length to the next call. Use final=True before
    sampling, with append("") if necessary. A deferred suffix is a heuristic,
    never a guarantee that earlier open IDs cannot change.
    """
    if type(defer) is not int or defer < 0:
        raise ValueError("defer must be a nonnegative integer")
    keep, remaining = stream.cache_update(delta, cached_tokens)
    if final or not defer:
        return keep, remaining
    # Retain previously computed matching IDs. Only defer new work and never
    # hold back a suffix already sealed by the tokenizer.
    end = max(keep, stream.committed, keep + len(remaining) - defer)
    return keep, remaining[:end - keep]
