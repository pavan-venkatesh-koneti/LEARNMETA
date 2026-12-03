import html
import re

from django import template
from django.utils.safestring import mark_safe


register = template.Library()
HEADING_PATTERN = re.compile(r'^(#{1,4})\s+(.+)$')
UNORDERED_ITEM_PATTERN = re.compile(r'^\s*[-*]\s+(.+)$')
ORDERED_ITEM_PATTERN = re.compile(r'^\s*\d+[.)]\s+(.+)$')


@register.filter
def chat_markdown(value):
    lines = html.escape(str(value or '')).splitlines()
    blocks = []
    paragraph = []
    list_tag = None

    def flush_paragraph():
        if paragraph:
            blocks.append(
                '<p>' + '<br>'.join(_format_inline(line) for line in paragraph) + '</p>'
            )
            paragraph.clear()

    def close_list():
        nonlocal list_tag
        if list_tag:
            blocks.append(f'</{list_tag}>')
            list_tag = None

    for line in lines:
        heading = HEADING_PATTERN.match(line)
        unordered_item = UNORDERED_ITEM_PATTERN.match(line)
        ordered_item = ORDERED_ITEM_PATTERN.match(line)
        if heading:
            flush_paragraph()
            close_list()
            level = min(len(heading.group(1)) + 1, 6)
            blocks.append(f'<h{level}>{_format_inline(heading.group(2))}</h{level}>')
        elif unordered_item or ordered_item:
            flush_paragraph()
            next_list_tag = 'ol' if ordered_item else 'ul'
            if list_tag != next_list_tag:
                close_list()
                list_tag = next_list_tag
                blocks.append(f'<{list_tag}>')
            item = ordered_item or unordered_item
            blocks.append(f'<li>{_format_inline(item.group(1))}</li>')
        elif not line.strip():
            flush_paragraph()
            close_list()
        else:
            close_list()
            paragraph.append(line)

    flush_paragraph()
    close_list()
    return mark_safe(''.join(blocks))


def _format_inline(value):
    value = re.sub(r'`([^`]+)`', r'<code>\1</code>', value)
    value = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', value)
    return re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<em>\1</em>', value)
