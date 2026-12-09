"""Freeze gate for held-out datasets.

Each held-out dataset names the lowest freeze that may touch it: HEAD must carry a tag
``freeze-<n>`` with ``n`` at least that number (see PROTOCOL.md). An earlier freeze
cannot unlock a later test set.
"""

import re

from foldlink import provenance

REQUIRED = {"cvc-colonDB": 1, "far-polyp-seg": 2}  # held-out dataset -> lowest freeze


def freeze_tags() -> list[str]:
    tags = provenance._git("tag", "--points-at", "HEAD") or ""
    return [t for t in tags.split() if t.startswith("freeze")]


def require(dataset: str, tags: list[str] | None = None) -> None:
    need = REQUIRED.get(dataset)
    if need is None:
        return
    tags = freeze_tags() if tags is None else tags
    numbers = [int(m.group(1)) for t in tags if (m := re.fullmatch(r"freeze-(\d+)", t))]
    if not any(n >= need for n in numbers):
        raise PermissionError(
            f"{dataset} is held out; HEAD must carry the tag freeze-{need} (or later)"
        )
