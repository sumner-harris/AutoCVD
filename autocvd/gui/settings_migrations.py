"""GUI-side saved-settings migration helpers.

These values exist only to translate older persisted GUI settings into the
current application defaults. They are intentionally kept out of
`autocvd.instruments.settings`, which should describe only the active hardware
configuration.
"""

from __future__ import annotations

from typing import Dict, Mapping

from autocvd.instruments.settings import (
    PREVIOUS_OBJECTIVE_FOCUS_TEMPLATE,
    PREVIOUS_OBJECTIVE_STAGE_OFFSET_TEMPLATES,
)


def migrate_objective_focus_positions(
    loaded_positions: Mapping[int, int],
    current_template: Mapping[int, int],
) -> Dict[int, int]:
    result = dict(loaded_positions)

    if not {2, 5, 6}.issubset(PREVIOUS_OBJECTIVE_FOCUS_TEMPLATE):
        return result

    previous_gap_26 = PREVIOUS_OBJECTIVE_FOCUS_TEMPLATE[2] - PREVIOUS_OBJECTIVE_FOCUS_TEMPLATE[6]
    current_gap_26 = current_template[2] - current_template[6]
    if (result[2] - result[6]) == previous_gap_26:
        result[2] = int(result[6] + current_gap_26)

    previous_gap_56 = PREVIOUS_OBJECTIVE_FOCUS_TEMPLATE[5] - PREVIOUS_OBJECTIVE_FOCUS_TEMPLATE[6]
    current_gap_56 = current_template[5] - current_template[6]
    if (result[5] - result[6]) == previous_gap_56:
        result[5] = int(result[6] + current_gap_56)

    return result


def migrate_objective_stage_offsets(
    loaded_offsets: Mapping[int, Dict[str, int]],
    current_defaults: Mapping[int, Dict[str, int]],
) -> tuple[Dict[int, Dict[str, int]], bool]:
    result = dict(loaded_offsets)

    previous_templates = [
        {
            idx: {
                "x": int(template.get(idx, (0, 0))[0]),
                "y": int(template.get(idx, (0, 0))[1]),
            }
            for idx in range(1, 7)
        }
        for template in PREVIOUS_OBJECTIVE_STAGE_OFFSET_TEMPLATES.values()
    ]

    if result in previous_templates:
        return dict(current_defaults), True

    return result, False
