"""Page header formatter."""

from paginator import Page


def format_page_header(p: Page) -> str:
    return f"Page {p.page}/{p.total_pages} ({len(p.items)} of {p.total_items})"
