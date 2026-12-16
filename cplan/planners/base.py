"""Base classes shared by all planners: the Params dataclass pattern and the Planner interface.

Every planner is a [`Planner`][cplan.planners.base.Planner] subclass with a `Params` dataclass holding all its tunable
numbers with defaults; `Planner(**overrides)` replaces selected fields and rejects unknown names, so a typo in a
config fails at construction instead of silently using a default.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields, replace

from ..interface import PerceptionFrame, PlanOutput


class ConfigurationError(RuntimeError):
    """A planner is used with inputs or options it cannot work with.

    Examples: the nuPlan-only "route" path source or speed-limit mode on a frame without the needed
    frame.extra keys. Unlike runtime failures, which planners catch and turn into flagged fallbacks,
    this is re-raised so a misconfigured run fails loudly.
    """


def frame_speed_limit(frame: PerceptionFrame) -> float:
    """Return the desired speed of the nuPlan-only "speed_limit" modes (e.g. lattice / optim v_des_mode).

    It is the lane speed limit an adapter puts into frame.extra["speed_limit"] (e.g. the nuPlan example).

    Args:
        frame: The perception frame.

    Returns:
        The speed limit in m/s.

    Raises:
        ConfigurationError: frame.extra has no "speed_limit" or it is NaN.
    """
    v = frame.extra.get("speed_limit") if isinstance(frame.extra, dict) else None
    if v is None or not v == v:
        raise ConfigurationError(
            "speed_limit mode needs frame.extra['speed_limit'] (set by an adapter such as the nuPlan example; "
            "nuScenes frames have no speed limits: use the default mode 'current')"
        )
    return float(v)


@dataclass
class Params:
    """Base of the per-planner parameter dataclasses; every tunable number lives in a subclass with a default."""


class Planner(ABC):
    """A stand-alone planner: PerceptionFrame -> PlanOutput.

    Subclasses set `name` (the registry name) and `Params` (their dataclass) and implement `plan`.
    Construct with keyword overrides of Params fields; the resolved values are in `self.p`.

    Attributes:
        name: Registry name of the planner.
        Params: The planner's Params dataclass.
        p: The resolved Params instance.
    """

    name = "base"
    Params = Params

    def __init__(self, **overrides):
        """Resolve the params from the defaults and the overrides.

        Args:
            **overrides: Values for fields of `Params`.

        Raises:
            ValueError: An override names no field of `Params`.
        """
        known = {f.name for f in fields(self.Params)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; known {sorted(known)}")
        self.p = replace(self.Params(), **overrides)

    def params(self) -> dict:
        """Return the resolved parameters as a plain dict."""
        return asdict(self.p)

    @abstractmethod
    def plan(self, frame: PerceptionFrame) -> PlanOutput:
        """Plan for one frame.

        Args:
            frame: The perception frame.

        Returns:
            PlanOutput with N_STEPS waypoints (planning frame, metres) at t = DT ... HORIZON.
        """

    def reset(self):  # noqa: B027 - optional hook, deliberately a no-op by default
        """Reset per-scene state; called at each scene start (for planners with memory, e.g. warm starts)."""
