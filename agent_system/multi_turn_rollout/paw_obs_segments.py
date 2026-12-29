# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Observation segmentation helpers for PaW use-weighted world-model loss.

An observation string is cut into segments (ALFWorld: sentences / comma-separated
items such as ``a apple 1,``; WebShop: ``[SEP]`` items, one segment per
search-result row). The same segmentation is applied where the observation is a
world-model target (row t) and where it is read by the policy (prompts of rows
t+1 and t+2), so segment ids line up across rows.
"""

import re
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

SEG_TEXT_SEP = "\x1f"
# ALFWORLD_TEMPLATE(_NO_HIS) and WEBSHOP_TEMPLATE(_NO_HIS) both read "... current observation is: {obs}"
# and list the history as "[Observation k: '{obs}', Action k: '{action}']".
CUR_OBS_MARKER = "current observation is: "
WEBSHOP_SEP = " [SEP] "

_SEG_BOUNDARY = re.compile(r"[.,;:!?\n]")
_ENTITY = re.compile(r"\b[a-z]+ \d+\b")
_ACTION = re.compile(r"<action>(.*?)</action>", re.S | re.I)
_WEBSHOP_ITEM_SEP = re.compile(re.escape(WEBSHOP_SEP))
_WEBSHOP_ASIN = re.compile(r"'?B[0-9A-Z]{9}'?")
_WEBSHOP_CLICK = re.compile(r"\s*click\[(.+)\]\s*$", re.S | re.I)  # as WebShop's parse_action


def _cap_spans(spans: List[Tuple[int, int]], max_segments: int) -> Tuple[List[Tuple[int, int]], bool]:
    """Merge the spans beyond ``max_segments`` into the last kept one; returns (spans, truncated)."""
    truncated = len(spans) > max_segments
    if truncated:
        spans = spans[: max_segments - 1] + [(spans[max_segments - 1][0], spans[-1][1])]
    return spans, truncated


def split_obs_segments(text: str, max_segments: int) -> Tuple[List[Tuple[int, int]], bool]:
    """Split an ALFWorld ``text`` into contiguous character spans that cover the whole string.

    A segment ends right after a punctuation mark or newline; the whitespace that
    follows belongs to the next segment, so a BPE token such as `` and`` falls in
    the segment it reads. Whitespace-only pieces are merged forward.

    Returns:
        (spans, truncated): spans beyond ``max_segments`` are merged into the last one.
    """
    spans = []
    start = 0
    for match in _SEG_BOUNDARY.finditer(text):
        end = match.end()
        if text[start:end].strip():
            spans.append((start, end))
            start = end
    if start < len(text):
        if text[start:].strip() or not spans:
            spans.append((start, len(text)))
        else:
            spans[-1] = (spans[-1][0], len(text))
    return _cap_spans(spans, max_segments)


def split_webshop_obs_segments(text: str, max_segments: int) -> Tuple[List[Tuple[int, int]], bool]:
    """Split a WebShop observation into its ``[SEP]`` items; a search-result row is one segment.

    An item that is an ASIN (``'B09KP78G37'``) opens a row that also takes the next
    two items (title, price), stopping early at another ASIN; every other item
    (``'Back to Search'``, ``'Next >'``, an option, ``'Buy Now'``, ...) is a segment
    of its own. The `` [SEP] `` between two segments belongs to neither, so its
    tokens keep segment id 0; the separators inside a row belong to the row.

    Returns:
        (spans, truncated): spans beyond ``max_segments`` are merged into the last one.
    """
    items = []
    start = 0
    for match in _WEBSHOP_ITEM_SEP.finditer(text):
        if text[start:match.start()].strip():
            items.append((start, match.start()))
        start = match.end()
    if text[start:].strip():
        items.append((start, len(text)))

    spans = []
    row_left = 0  # items still to join the current search-result row
    for a, b in items:
        is_asin = _WEBSHOP_ASIN.fullmatch(text[a:b].strip()) is not None
        if row_left and not is_asin:
            spans[-1] = (spans[-1][0], b)
            row_left -= 1
            continue
        spans.append((a, b))
        row_left = 2 if is_asin else 0
    return _cap_spans(spans, max_segments)


def token_seg_ids_from_offsets(
    offsets: Sequence[Tuple[int, int]],
    seg_spans: Sequence[Tuple[int, int]],
    char_base: int = 0,
    id_offset: int = 0,
) -> List[int]:
    """Map each token to ``id_offset + k + 1`` for the segment k it overlaps most (ties: earlier), else 0.

    ``offsets`` are character offsets (fast-tokenizer ``offset_mapping``) into a
    text in which the segmented string starts at ``char_base``. Overlap (rather
    than the first character) keeps tokens such as `` You`` or ``'You`` whose
    leading space / quote lies just outside the observation.
    """
    ids = [0] * len(offsets)
    k = 0
    for j, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        a, b = a - char_base, b - char_base
        while k < len(seg_spans) and seg_spans[k][1] <= a:
            k += 1
        if k == len(seg_spans):
            break
        best, best_overlap = 0, 0
        m = k
        while m < len(seg_spans) and seg_spans[m][0] < b:
            overlap = min(b, seg_spans[m][1]) - max(a, seg_spans[m][0])
            if overlap > best_overlap:
                best, best_overlap = m + 1, overlap
            m += 1
        if best:
            ids[j] = id_offset + best
    return ids


def locate_marked_obs(prompt_text: str, cur_obs: Optional[str], prev_obs: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    """Return character starts of the current and the most recent history observation in an ALFWorld / WebShop prompt."""
    marker = prompt_text.rfind(CUR_OBS_MARKER)
    if marker < 0:
        return None, None
    cur_pos = prompt_text.find(cur_obs, marker + len(CUR_OBS_MARKER)) if cur_obs else -1
    prev_pos = prompt_text.rfind(prev_obs, 0, marker) if prev_obs else -1
    return (cur_pos if cur_pos >= 0 else None), (prev_pos if prev_pos >= 0 else None)


def extract_action_text(response_text: str, env_name: str = "") -> str:
    """Content of the selected environment action block, or an empty string."""
    if env_name.lower() == "search":
        from agent_system.environments.env_package.search.projection import find_search_action_block

        match = find_search_action_block(response_text or "")
        return match.group(1).strip() if match else ""
    matches = _ACTION.findall(response_text or "")
    return matches[-1].strip() if matches else ""


def extract_entities(text: str) -> Set[str]:
    """ALFWorld object / receptacle names such as ``apple 1`` or ``countertop 2``."""
    return set(_ENTITY.findall((text or "").lower()))


def extract_webshop_action_entities(action_text: str) -> Set[str]:
    """The element clicked by a WebShop ``click[...]`` action, lower-cased; ``search[...]`` has none."""
    match = _WEBSHOP_CLICK.match(action_text or "")
    return {match.group(1).strip().lower()} if match else set()


def extract_webshop_seg_entities(seg_text: str) -> Set[str]:
    """The unquoted, lower-cased ``[SEP]`` items of a WebShop segment (a row: ASIN, title and price)."""
    items = (item.strip().strip("'").strip().lower() for item in (seg_text or "").split("[SEP]"))
    return {item for item in items if item}


class ObsSegProfile(NamedTuple):
    """How one environment's observations are segmented, located in prompts and matched to actions."""

    split: Callable[[str, int], Tuple[List[Tuple[int, int]], bool]]
    locate: Callable[[str, Optional[str], Optional[str]], Tuple[Optional[int], Optional[int]]]
    action_entities: Callable[[str], Set[str]]  # entities referenced by an <action> text
    seg_entities: Callable[[str], Set[str]]  # entities a segment text contains ("key" if they intersect)


OBS_PROFILES: Dict[str, ObsSegProfile] = {
    "alfworld": ObsSegProfile(split_obs_segments, locate_marked_obs, extract_entities, extract_entities),
    "webshop": ObsSegProfile(
        split_webshop_obs_segments, locate_marked_obs, extract_webshop_action_entities, extract_webshop_seg_entities
    ),
}


def get_obs_profile(env_name: str) -> ObsSegProfile:
    for key, profile in OBS_PROFILES.items():
        if key in env_name.lower():
            return profile
    raise NotImplementedError(
        f"paw.use_weight has no observation profile for env {env_name!r}; supported: {sorted(OBS_PROFILES)}."
    )


def validate_use_weight_env(env_name: str, method: str) -> None:
    # Search token-level weighting uses explicit prompt offsets rather than segments.
    if env_name.lower() == "search" and method in {"v3", "v4"}:
        return
    get_obs_profile(env_name)
