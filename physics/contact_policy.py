"""Pair-only contact coefficients in MuJoCo order. No global priority tiers."""

from math import isfinite

ORDER = ["slide_1", "slide_2", "torsion_m", "roll_1_m", "roll_2_m"]
RULES = ("measured", "override", "verified", "approximation")


def resolve(table, surface, role):
    if table.get("order") != ORDER or role not in table["targets"]:
        raise ValueError("unknown friction order or target")
    target = table["targets"][role]
    key = surface + "/" + target

    def row(name):
        records = table["pairs"].get(name)
        if not records or set(records) - set(RULES):
            raise ValueError(f"missing or invalid contact rule: {name}")
        rule = next(r for r in RULES if r in records)
        item = records[rule]
        if not isinstance(item.get("source"), str) or not item["source"].strip():
            raise ValueError("missing contact provenance")
        return rule, item

    rule, item = row(key)
    details = {}
    if "relative_to" in item:
        base = item["relative_to"]
        scale = item["factor"]
        if (
            rule != "override"
            or "values" in item
            or base == key
            or base.split("/")[-1] != target
            or type(scale) not in (float, int)
            or not 0 < scale < 1
        ):
            raise ValueError("invalid low friction experiment")
        origin, reference = row(base)
        if "values" not in reference or "relative_to" in reference:
            raise ValueError("nested contact factor")
        if any(type(v) not in (int, float) for v in reference["values"]):
            raise ValueError("invalid base contact coefficients")
        values = [v * scale for v in reference["values"]]
        details.update(
            relative_to=base,
            factor=scale,
            base_rule=origin,
            base_source=reference["source"],
        )
    else:
        values = item["values"]
    if len(values) != 5 or any(
        type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in values
    ):
        raise ValueError("expected five finite positive coefficients")
    return {
        "policy": table["id"],
        "interface": key,
        "rule": rule,
        "source": item["source"],
        "values": list(values),
        **details,
    }


def between(table, a, b):
    """Object/object row. Same precedence and checks as resolve, never a fallback."""
    key = "/".join(sorted((a, b)))
    records = table["between"].get(key)
    if table.get("order") != ORDER or not records or set(records) - set(RULES):
        raise ValueError(f"missing or invalid contact rule: {key}")
    rule = next(r for r in RULES if r in records)
    item = records[rule]
    values = item["values"]
    if (
        not isinstance(item.get("source"), str)
        or not item["source"].strip()
        or len(values) != 5
        or any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in values)
    ):
        raise ValueError(f"invalid contact row: {key}")
    return {
        "policy": table["id"],
        "interface": key,
        "rule": rule,
        "source": item["source"],
        "values": list(values),
    }
