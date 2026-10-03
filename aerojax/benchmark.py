"""Framework-neutral defaults for the versioned AeroJAX benchmark protocol.

These values describe experiments, not simulator dynamics. Environments emit raw
immediate rewards and a separate continuation mask. Learners apply gamma once;
GAE lambda is a reference estimator setting for algorithms that use GAE.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkProtocol:
    revision: str = "5.0"
    gamma: float = 0.9999
    gae_lambda: float = 0.95
    timestep_seconds: float = 0.1


BENCHMARK_PROTOCOL = BenchmarkProtocol()
