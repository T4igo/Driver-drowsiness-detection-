"""Dependency-free eye aspect ratio calculation shared by desktop demos."""
from math import hypot


def eye_aspect_ratio(points):
    """Compute EAR from six ordered (x, y) eye landmarks."""
    if len(points) != 6:
        raise ValueError("Expected exactly six eye landmarks")
    horizontal = hypot(points[0][0] - points[3][0],
                       points[0][1] - points[3][1])
    if horizontal <= 1e-6:
        return 0.0
    first = hypot(points[1][0] - points[5][0],
                  points[1][1] - points[5][1])
    second = hypot(points[2][0] - points[4][0],
                   points[2][1] - points[4][1])
    return (first + second) / (2 * horizontal)
