from decimal import Decimal

from invoice import calculate_total


def test_coupon_applied_before_tax():
    # (100.00 - 20.00) * 1.10 = 88.00 (buggy tax-first returns 90.00)
    assert calculate_total(Decimal("100.00"), Decimal("20.00"), Decimal("0.10")) == Decimal("88.00")


def test_zero_coupon():
    assert calculate_total(Decimal("100.00"), Decimal("0.00"), Decimal("0.10")) == Decimal("110.00")


def test_coupon_exceeding_subtotal_floors_at_zero():
    assert calculate_total(Decimal("15.00"), Decimal("25.00"), Decimal("0.20")) == Decimal("0.00")
