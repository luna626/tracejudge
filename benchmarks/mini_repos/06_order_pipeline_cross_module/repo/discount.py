"""Discount calculation module."""

from decimal import Decimal


def compute_discount(subtotal: Decimal, quantity: int) -> Decimal:
    """Return bulk discount amount (5% per 10 units)."""
    rate = Decimal("0.05") * (quantity // 10)
    return (subtotal * rate).quantize(Decimal("0.01"))
