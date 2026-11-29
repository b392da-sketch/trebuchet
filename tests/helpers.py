import math

from trebsim import EnvironmentConfig, MachineConfig, ProjectileConfig, SimulationConfig, SolverConfig

TIGHT = SolverConfig(rtol=1e-12, atol=1e-14)


def cfg(machine=None, projectile=None, environment=None, solver=None):
    return SimulationConfig(machine=machine or MachineConfig(),
                            projectile=projectile or ProjectileConfig(),
                            environment=environment or EnvironmentConfig(),
                            solver=solver or SolverConfig())


# a projectile so light that it does not load the machine (relative effect ~1e-10)
GHOST = ProjectileConfig(name="ghost", mass=1e-10)
