"""Bounds on public overlays. Shared by model tools and local renderers."""
from types import MappingProxyType

ANNOTATION_SECONDS = 7
PINNED_SECONDS = 30
PINNED_LIMIT = 16
TEMPORARY_LIMIT = 64
CAPTION_LIMIT = 2048
ANNOTATION_LIMIT = 96
LINE_POINTS = 64
COLORS = ("mint", "blue", "red", "yellow")
POINTS = MappingProxyType({"arrow": 2, "box": 2, "circle": 2, "line": 2, "label": 1, "clear": 0})


def valid_shape(shape, points, *, allow_clear=False):
    if (type(shape) is not str or shape not in POINTS or type(points) is not list
            or (shape == "clear" and not allow_clear)):
        return False
    return POINTS[shape] <= len(points) <= (LINE_POINTS if shape == "line" else POINTS[shape])


def valid_text(value, limit):
    return (type(value) is str and len(value) <= limit and "\ufffd" not in value
            and all(c.isprintable() or c in "\n\t" for c in value))
