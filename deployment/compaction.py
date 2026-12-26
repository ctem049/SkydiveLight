"""Resolve compaction once per model, after CLI and endpoint overrides."""


def configure(route, context, *, threshold=None, **overrides):
    """An omitted background shares only this route's resident, never its session."""
    from dataclasses import asdict
    from server.memory.window import LongContext

    background = route.get("background", "shared")
    if background is False:
        if "memory" in route or threshold is not None or overrides:
            raise ValueError("compaction settings require an enabled background")
        del route["background"]
        return
    if background == "shared":
        route["background"] = dict(route["foreground"])
    elif not isinstance(background, dict):
        raise ValueError("use background = false, shared, or a [background] target")

    table = route.get("memory", {})
    if not isinstance(table, dict):
        raise ValueError("expected a [memory] table")
    limit = table.get("limit", context)
    if type(limit) is not int or not 0 < limit <= context:
        raise ValueError("memory exceeds the CLI context")
    reserve = min(65536, limit // 8)
    trigger = table.get("threshold", min(393216, limit * 3 // 8))
    # A full deployment limit also bounds CLI overrides. For a partial
    # profile derive the remaining parameters from the requested trigger.
    if threshold is not None and "limit" not in table:
        trigger = threshold
    if not isinstance(trigger, int) or not 8192 < trigger < limit:
        raise ValueError("compaction threshold does not fit the selected context")
    base = LongContext()
    if trigger < base.threshold:
        base = base.with_threshold(trigger)
    values = asdict(base) | dict(limit=limit, reserve=reserve, high=max(limit // 2, trigger + 1))
    current = LongContext(**(values | table | overrides | {"threshold": trigger}))
    if threshold is not None and "limit" in table:
        current = current.with_threshold(threshold)
    route["memory"] = asdict(current)
