"""Chunking: cut a text into spans (start, end) of characters."""

import re

PY_BOUNDARY = re.compile(r"^[ \t]*(?:async def|def|class) ", re.MULTILINE)
MD_BOUNDARY = re.compile(r"^#{1,6} ", re.MULTILINE)


def split_lines(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Return the span of every line between start and end."""
    spans: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        newline = text.find("\n", pos, end)
        stop = end if newline == -1 else newline + 1
        spans.append((pos, stop))
        pos = stop
    return spans


def pack(pieces: list[tuple[int, int]],
         max_size: int) -> list[tuple[int, int]]:
    """Glue neighbour pieces together while they fit in max_size."""
    chunks: list[tuple[int, int]] = []
    if not pieces:
        return chunks
    box_start, box_end = pieces[0]

    for start, end in pieces[1:]:
        if end - box_start <= max_size:
            box_end = end
        else:
            chunks.append((box_start, box_end))
            box_start, box_end = start, end
    chunks.append((box_start, box_end))
    return chunks


def make_small(text: str, span: tuple[int, int],
               max_size: int) -> list[tuple[int, int]]:
    """Cut one span into pieces of at most max_size characters."""
    start, end = span
    if end - start <= max_size:
        return [span]
    pieces: list[tuple[int, int]] = []
    for line_start, line_end in split_lines(text, start, end):
        if line_end - line_start <= max_size:
            pieces.append((line_start, line_end))
        else:
            for pos in range(line_start, line_end, max_size):
                pieces.append((pos, min(pos + max_size, line_end)))
    return pack(pieces, max_size)


def split_sections(text: str, is_python: bool) -> list[tuple[int, int]]:
    """Cut text before every def / class, or before every title."""
    pattern = PY_BOUNDARY if is_python else MD_BOUNDARY
    starts = [0] + [m.start() for m in pattern.finditer(text) if m.start() > 0]
    ends = starts[1:] + [len(text)]
    return list(zip(starts, ends))


def overlap_chunks(text: str, spans: list[tuple[int, int]],
                   max_size: int) -> list[tuple[int, int]]:
    """Return extra chunks that cover the border between two chunks."""
    extra: list[tuple[int, int]] = []
    for (a_start, a_end), (b_start, b_end) in zip(spans, spans[1:]):
        start = text.rfind("\n", 0, (a_start + a_end) // 2) + 1
        end = text.rfind("\n", 0, (b_start + b_end) // 2) + 1
        if a_start < start < end and end - start <= max_size:
            extra.append((start, end))
    return extra


def chunk_file(path: str, text: str,
               max_size: int) -> list[tuple[int, int]]:
    """Chunk a file with the strategy that fits its type."""
    sections = split_sections(text, path.endswith(".py"))
    pieces: list[tuple[int, int]] = []
    for section in sections:
        pieces.extend(make_small(text, section, max_size))
    spans = [(start, end) for start, end in pack(pieces, max_size)
             if text[start:end].strip()]
    return sorted(spans + overlap_chunks(text, spans, max_size))
