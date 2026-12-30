from decimal import Decimal

from checkout import finalize_order


def test_checkout_applies_capped_discount():
    # 100 units would be 50% uncapped, must be capped at 30% -> 70.00 payable.
    assert finalize_order(Decimal("100.00"), quantity=100) == Decimal("70.00")


def test_checkout_small_order():
    assert finalize_order(Decimal("50.00"), quantity=5) == Decimal("50.00")
