"""Pagination helper."""

import math
from dataclasses import dataclass


@dataclass
class Page:
    page: int
    per_page: int
    total_items: int
    total_pages: int
    items: list[object]


def paginate(items: list[object], page: int = 1, per_page: int = 10) -> Page:
    if per_page <= 0:
        raise ValueError("per_page must be > 0")
    total_pages = math.ceil(len(items) / per_page)
    start = (page - 1) * per_page
    return Page(
        page=page,
        per_page=per_page,
        total_items=len(items),
        total_pages=total_pages,
        items=items[start : start + per_page],
    )
