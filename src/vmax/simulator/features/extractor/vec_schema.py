# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Feature schema maps and parsing utilities for vectorized observation extractors."""

from __future__ import annotations

from typing import Any

from waymax import datatypes


FEATURE_MAP = {
    "waypoints": ("xy",),
    "velocity": ("vel_xy",),
    "speed": ("speed",),
    "yaw": ("yaw",),
    "size": ("length", "width"),
    "valid": ("valid",),
    "direction": ("dir_xy",),
    "types": ("types",),
    "state": ("state",),
    "object_types": ("object_types",),
}


TYPE_MAP = {
    "lane_center": [datatypes.MapElementIds.LANE_SURFACE_STREET, datatypes.MapElementIds.LANE_FREEWAY],
    "road_edge": [datatypes.MapElementIds.ROAD_EDGE_BOUNDARY, datatypes.MapElementIds.ROAD_EDGE_MEDIAN],
    "road_line": [
        datatypes.MapElementIds.ROAD_LINE_BROKEN_SINGLE_WHITE,
        datatypes.MapElementIds.ROAD_LINE_SOLID_SINGLE_WHITE,
        datatypes.MapElementIds.ROAD_LINE_SOLID_DOUBLE_WHITE,
        datatypes.MapElementIds.ROAD_LINE_BROKEN_SINGLE_YELLOW,
        datatypes.MapElementIds.ROAD_LINE_BROKEN_DOUBLE_YELLOW,
        datatypes.MapElementIds.ROAD_LINE_SOLID_SINGLE_YELLOW,
        datatypes.MapElementIds.ROAD_LINE_SOLID_DOUBLE_YELLOW,
        datatypes.MapElementIds.ROAD_LINE_PASSING_DOUBLE_YELLOW,
    ],
    "traffic_signs": [
        datatypes.MapElementIds.STOP_SIGN,
        datatypes.MapElementIds.CROSSWALK,
        datatypes.MapElementIds.SPEED_BUMP,
    ],
    "bike_lane": [datatypes.MapElementIds.LANE_BIKE_LANE],
    "unknown": [
        datatypes.MapElementIds.LANE_UNDEFINED,
        datatypes.MapElementIds.UNKNOWN,
        datatypes.MapElementIds.ROAD_EDGE_UNKNOWN,
    ],
}



def resolve_roadgraph_element_types(raw_element_types: list[Any] | None) -> list[int] | None:
    """Resolve raw integer/meta-type roadgraph filter list into MapElementIds."""
    if raw_element_types is None:
        return None
    resolved: list[int] = []
    for element_type in raw_element_types:
        if isinstance(element_type, int):
            resolved.append(element_type)
        elif isinstance(element_type, str) and element_type in TYPE_MAP:
            resolved.extend(TYPE_MAP[element_type])
        else:
            print(f"Warning: Unknown element type '{element_type}'")
    return resolved


def extract_feature_keys(feature_names: list[str]) -> list[str]:
    """Expand high-level feature names into underlying Waymax attribute names."""
    result: list[str] = []
    for key in feature_names:
        if key not in FEATURE_MAP:
            print(f"Warning: Unknown feature name '{key}' not found in FEATURE_MAP")
            continue
        result.extend(FEATURE_MAP[key])
    return result
