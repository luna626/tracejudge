from formatter import format_page_header
from paginator import paginate


def test_empty_list_returns_zero_pages():
    p = paginate([], page=1, per_page=5)
    assert p.total_pages == 0
    assert p.items == []
    assert format_page_header(p) == "Empty (0 items)"


def test_out_of_bounds_page_returns_empty_items():
    p = paginate([1, 2, 3], page=5, per_page=2)
    assert p.total_pages == 2
    assert p.items == []


def test_non_positive_page_returns_empty_items():
    p = paginate([1, 2, 3], page=0, per_page=2)
    assert p.items == []


def test_normal_page_formatting():
    p = paginate([10, 20, 30], page=2, per_page=2)
    assert p.items == [30]
    assert format_page_header(p) == "Page 2/2 (1 of 3)"
