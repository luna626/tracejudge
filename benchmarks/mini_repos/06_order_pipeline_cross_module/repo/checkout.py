"""Order checkout module consuming `compute_discount`."""

from decimal import Decimal

from discount import compute_discount


def finalize_order(subtotal: Decimal, quantity: int) -> Decimal:
    """Compute final payable amount after bulk discount."""
    discount_amount = compute_discount(subtotal, quantity)
    return max(Decimal("0.00"), subtotal - discount_amount)
