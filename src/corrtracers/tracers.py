from enum import Enum


class TracerType(Enum):
    """Enumeration of cosmological tracer types."""

    PECULIAR_VELOCITY = "u"
    GALAXY_CLUSTERING = "g"
    BBH_CLUSTERING = "b"
    CMB_LENSING = "k"
    WEAK_LENSING = "wl"
