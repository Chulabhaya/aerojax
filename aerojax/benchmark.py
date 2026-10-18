"""Paper scenario construction, shared by standalone users and training integrations."""

from .aerojax_env import AeroJAX
from .scenarios import ScenarioBuilder

PAPER_TEAM_SIZES = (2, 4, 8)
PAPER_HORIZON = 5000


def make_paper_scenario(team_size: int = 8, **kwargs) -> AeroJAX:
    """Build the submission's empty-map, partially observed dogfight scenario.

    Keyword overrides support diagnostics; the defaults reproduce the benchmark.
    """
    if team_size not in PAPER_TEAM_SIZES:
        raise ValueError(f"Paper team sizes are {PAPER_TEAM_SIZES}; received {team_size}.")
    builder = ScenarioBuilder.from_config(
        {
            "team_0": {"default": team_size},
            "team_1": {"default": team_size},
            "kwargs": {"maps": "empty"},
        }
    )
    return builder.make(**({"max_episode_length": PAPER_HORIZON} | kwargs))
