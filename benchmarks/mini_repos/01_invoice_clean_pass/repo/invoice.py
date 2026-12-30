"""Invoice total calculator."""

from decimal import ROUND_HALF_UP, Decimal


def calculate_total(subtotal: Decimal, coupon_discount: Decimal, tax_rate: Decimal) -> Decimal:
    """Subtract flat coupon_discount BEFORE applying tax_rate (floored at 0.00)."""
    # BUG: Currently applies tax before subtracting the coupon.
    taxed = subtotal * (Decimal("1") + tax_rate)
    total = max(Decimal("0.00"), taxed - coupon_discount)
    return total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
