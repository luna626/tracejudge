from decimal import Decimal

from discount import compute_discount


def test_bulk_discount_basic():
    assert compute_discount(Decimal("100.00"), quantity=20) == Decimal("10.00")
