"""Pakistani rupee formatting: lakh, crore, and Pakistani digit grouping.

1 lakh = Rs 100,000. 1 crore = Rs 10,000,000 (100 lakh).
Pakistani grouping puts a comma after the first three digits from the
right, then every two digits: 32500000 -> 3,25,00,000.
"""

CRORE = 10_000_000
LAKH = 100_000


def pakistani_grouping(value: int) -> str:
    """Group digits the Pakistani way: 32500000 -> '3,25,00,000'."""
    digits = str(int(value))
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while len(head) > 2:
        groups.append(head[-2:])
        head = head[:-2]
    groups.append(head)
    groups.reverse()
    return ",".join(groups + [tail])


def _trim(number: float) -> str:
    """Format to two decimals, dropping useless trailing zeros."""
    text = f"{number:.2f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_lakh_crore(value: float) -> str:
    """Short price: 'Rs 3.25 crore', 'Rs 86.6 lakh', or 'Rs 45,000'."""
    value = float(value)
    if value >= CRORE:
        return f"Rs {_trim(value / CRORE)} crore"
    if value >= LAKH:
        return f"Rs {_trim(value / LAKH)} lakh"
    return f"Rs {pakistani_grouping(int(round(value)))}"


def format_pkr(value: float) -> str:
    """Full price: 'Rs 3.25 crore (Rs 3,25,00,000)'."""
    value = float(value)
    if value >= LAKH:
        return f"{format_lakh_crore(value)} (Rs {pakistani_grouping(int(round(value)))})"
    return f"Rs {pakistani_grouping(int(round(value)))}"


def format_price_per_marla(value: float) -> str:
    """Price per marla: 'Rs 32.5 lakh per marla'."""
    return f"{format_lakh_crore(value)} per marla"
