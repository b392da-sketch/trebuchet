import pytest

from trebsim import SimulationConfig, simulate


@pytest.fixture(scope="session")
def default_result():
    return simulate(SimulationConfig())
