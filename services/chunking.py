def split_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Slide a character window, preferring a nearby word boundary."""
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            lower = start + max(size * 3 // 4, overlap + 1)
            boundary = max(text.rfind(c, lower, end) for c in " \n\t")
            if boundary != -1:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == len(text):
            break
        start = end - overlap
    return chunks
