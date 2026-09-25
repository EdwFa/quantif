"""Three-way acceptance and the locked decision Δ_U."""

from __future__ import annotations


def accept_higher(low: float, high: float, threshold: float) -> str:
    if low >= threshold:
        return "pass"
    if high < threshold:
        return "fail"
    return "inconclusive"


def accept_lower(low: float, high: float, threshold: float) -> str:
    if high <= threshold:
        return "pass"
    if low > threshold:
        return "fail"
    return "inconclusive"


def accept_range(low: float, high: float, lower: float, upper: float) -> str:
    if low >= lower and high <= upper:
        return "pass"
    if high < lower or low > upper:
        return "fail"
    return "inconclusive"


def aggregate_local(statuses: list[str]) -> str:
    """Any local fail blocks the component. Pass requires every group to pass."""
    if not statuses:
        return "inconclusive"
    if any(status == "fail" for status in statuses):
        return "fail"
    if any(status == "inconclusive" for status in statuses):
        return "inconclusive"
    if all(status == "pass" for status in statuses):
        return "pass"
    return "inconclusive"


def decide(components: list[dict], ready: bool) -> tuple[str, list[str]]:
    """Map mandatory component statuses to Δ_U.

    A proven fail is reported even when the dataset is otherwise unready.
    A mandatory component that cannot be evaluated stays in the conjunction
    as inconclusive. Local statuses must already be aggregated into `status`.
    """
    mandatory = [component for component in components if component["mandatory"]]
    if not mandatory:
        return "inconclusive", ["no_mandatory_components"]

    fails = [component for component in mandatory if component["status"] == "fail"]
    inconclusive = [component for component in mandatory if component["status"] == "inconclusive"]
    if fails:
        reasons = [f"fail:{component['name']}" for component in fails]
        if not ready:
            reasons.append("ready_false")
        return "fail", reasons

    reasons: list[str] = []
    if not ready:
        reasons.append("ready_false")
    reasons.extend(f"inconclusive:{component['name']}" for component in inconclusive)
    if reasons:
        return "inconclusive", reasons
    if all(component["status"] == "pass" for component in mandatory):
        return "pass", []
    return "inconclusive", ["unresolved"]
