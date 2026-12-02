from enum import Enum


class MoveCategory(str, Enum):
    """How a move deals damage (or doesn't)."""

    PHYSICAL = "Physical"
    SPECIAL = "Special"
    STATUS = "Status"