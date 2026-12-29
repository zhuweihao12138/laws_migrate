"""ALFWorld observation segmentation and action-entity matching."""
from __future__ import annotations
import re

_BOUNDARY = re.compile(r"(?<=[.,;:!?])\s+|\n+")

def split_observation(text: str, max_segments: int = 64) -> list[str]:
    pieces = [p for p in _BOUNDARY.split(str(text).strip()) if p.strip()]
    if not pieces: return [str(text)] if str(text).strip() else []
    if len(pieces) > max_segments: pieces = pieces[:max_segments-1] + [" ".join(pieces[max_segments-1:])]
    return pieces

def extract_entities(action: str) -> set[str]:
    text = str(action).lower().replace("_", " ")
    # ALFWorld object/location names are usually numbered instances.
    found = set()
    for match in re.finditer(r"\b([a-z][a-z ]{0,32}?)\s+(\d+)\b", text):
        words = match.group(1).strip().split()
        number = match.group(2)
        if words:
            found.add(f"{words[-1]} {number}")
            if len(words) >= 2:
                found.add(f"{words[-2]} {words[-1]} {number}")
    return found

def key_segment_mask(segments, actions) -> list[bool]:
    entities = set().union(*(extract_entities(a) for a in actions)) if actions else set()
    return [bool(entities) and any(e in str(segment).lower() for e in entities) for segment in segments]

def token_segment_ids(tokenizer, text: str, segments) -> list[int]:
    if not segments: return []
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = []; cursor = 0
    for index, segment in enumerate(segments, 1):
        clean = str(segment).strip()
        start = text.lower().find(clean.lower(), cursor)
        if start < 0:
            start = cursor
        end = min(len(text), start + len(clean))
        spans.append((start, end, index)); cursor = end
    result = []
    for start, end in encoded.get("offset_mapping", []):
        owner = 0
        for seg_start, seg_end, index in spans:
            if start < seg_end and end > seg_start:
                owner = index; break
        result.append(owner)
    return result
