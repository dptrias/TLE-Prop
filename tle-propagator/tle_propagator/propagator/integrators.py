# integrators.py

"""
Integrator registry and base utilities.

This file provides:
- The @integrator decorator for registering integrators.
- Optional timing instrumentation.
- Support for:
    * single-step integrators
    * fixed multi-step integrators
    * variable-step integrators

Each integrator receives:
    y0       initial state vector
    t0           initial time
    tf           final time
    dynamics     object with derivative function dy/dt = f(t, y)
    **kwargs     extra parameters (e.g., tolerances, precision)
"""

from collections.abc import Callable
from time import perf_counter
import inspect
from functools import wraps

import numpy as np


class IntegrationResult:
    """
    Container for the results of an integration.
    """

    def __init__(
        self, 
        times: np.ndarray, 
        states: np.ndarray, 
        elapsed: float
    ) -> None:
        self.times = times
        self.states = states
        self.elapsed = elapsed

# FUNCTIONALITIES
INTEGRATOR_REGISTRY: dict[str, Callable] = {}
def integrator(name: str):
    """
    Decorator that registers an integrator function under a name.
    """
    def decorator(func: Callable) -> Callable:
        
        @wraps(func)
        def wrapper(
            state0: np.ndarray,
            dynamics: Callable[[float, np.ndarray], np.ndarray],
            **kwargs
        ) -> IntegrationResult:
            start = perf_counter()
            y, t = func(state0, dynamics, **kwargs)
            elapsed = perf_counter() - start
            return IntegrationResult(states=y, times=t, elapsed=elapsed)

        INTEGRATOR_REGISTRY[name] = wrapper
        return wrapper

    return decorator

def get_integrator_options(name: str) -> set[str]:
    """
    Names of the optional parameters an integrator accepts.
    """
    params = inspect.signature(get_integrator(name)).parameters
    return {p for p in params if p not in ("y0", "dynamics", "times")}

def get_integrator(name: str) -> Callable:
    """
    Retrieve a registered integrator by name.
    """
    if name not in INTEGRATOR_REGISTRY:
        raise ValueError(f"Integrator '{name}' not found. Available: {list(INTEGRATOR_REGISTRY.keys())}")
    return INTEGRATOR_REGISTRY[name]

def allocate_solution(y0: np.ndarray, N: int) -> np.ndarray:
    """
    Create state array of size 6xN_steps.
    """
    y = np.zeros((6, N), dtype=y0.dtype)
    y[:, 0] = y0
    return y

## INTEGRATION SCHEMES
# Euler method
class Euler:
    """
    Explict Euler method with fixed step.
    """

    def __init__(
        self,
        f: Callable[[float, np.ndarray], np.ndarray],
    ) -> None:
        self.f = f

    def step(
        self,
        t: float,
        y: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """
        Perform a single Euler step.
        """
        return y + self.f(t, y) * dt


@integrator("euler")
def euler(
    y0: np.ndarray,
    dynamics: Callable,
    times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Explict Euler method over a time vector.
    """
    N_steps = len(times)
    t = times
    integrator = Euler(dynamics)
    y = allocate_solution(y0, len(t))

    for i in range(1, N_steps):
        y[:, i] = integrator.step(t[i-1], y[:, i-1], t[i] - t[i-1]) 
    return y, t

# Runge-Kutta 5(4) method
# Butcher tableau coefficients derived by Tsitouras (2011)
C_TS  = np.array([0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0]).T
B5_TS = np.array([0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774, 0.0]).T
B4_TS = np.array([0.001780011052226, 0.000816434459657, -0.007880878010262, 0.144711007173263, -0.582357165452555, 0.458082105929187, 1.0/66.0]).T
A_TS  = np.array([
    [0.0,                   0.0,                0.0,                0.0,                  0.0,                  0.0,               0.0],
    [0.161,                 0.0,                0.0,                0.0,                  0.0,                  0.0,               0.0],
    [-0.008480655492356992, 0.3354806554923570, 0.0,                0.0,                  0.0,                  0.0,               0.0],
    [2.897153057105495,     -6.359448489975075, 4.362295432869581,  0.0,                  0.0,                  0.0,               0.0],
    [5.32586482843926,      -11.74888356406283, 7.495539342889836,  -0.09249506636175525, 0.0,                  0.0,               0.0],
    [5.86145544294642,      -12.92096931784711, 8.159367898576159,  -0.07158497328140100, -0.02826905039406838, 0.0,               0.0],
    [0.09646076681806523,   0.01,               0.4798896504144996, 1.379008574103742,    -3.290069515436081,   2.324710524099774, 0.0]
])
class RungeKutta45:
    """
    Runge Kutta 5(4) integrator with FSAL and embedded error estimate.
    Error control uses mixed absolute and relative tolerances.
    Reference: https://www.sciencedirect.com/science/article/pii/S0898122111004706
    """

    def __init__(
        self,
        f: Callable[[float, np.ndarray], np.ndarray],
        rtol: float = 1e-6,
        atol: float | np.ndarray = 1e-9,
        dtmin: float = 1e-2,
        safety: float = 0.9,
        fac_min: float = 0.2,
        fac_max: float = 5.0,
    ) -> None:
        self.f = f
        self.rtol = rtol
        self.atol = np.asarray(atol, dtype=float)  # scalar or one value per state
        self.dtmin = dtmin
        self.safety = safety
        self.fac_min = fac_min
        self.fac_max = fac_max
        # Preallocate work arrays for the state vector
        self.k = np.empty((7, 6), dtype=float)  # Stages k0..k6 
        self.yi = np.empty(6, dtype=float)      # Intermediate y

    def step(
        self,
        t: float,
        y: np.ndarray,
        dt: float,
        k1: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform a single Tsitouras 5(4) step.

        Returns
        -------
        y5 : 5th-order solution at t + dt
        y4 : 4th-order embedded solution at t + dt
        k1 : last stage derivative (FSAL) = f(t + dt, y5)
        """
        k = self.k
        yi = self.yi

        # FSAL: reuse k1 from previous step if available
        if k1 is None:
            k[0, :] = self.f(t, y)
        else:
            k[0, :] = k1
            
        # Stages 2 to 7
        # k_i = f(t_i + c_i * dt_i, y_i + dt_i * sum_j a_ij * k_j)
        for i in range(1, 7):
            yi[:] = y + dt * (A_TS[i, :i] @ k[:i, :])
            k[i, :] = self.f(t + C_TS[i] * dt, yi)
            
        # 5th-order and 4th-order solutions
        return y + dt * (B5_TS @ k), y + dt * (B4_TS @ k), k[6, :] # type: ignore
    

    def error_norm(self, y: np.ndarray, y5: np.ndarray, y4: np.ndarray) -> float:
        """
        Scaled RMS error. A value <= 1 means the step meets the tolerance.
        scale_i = atol_i + rtol * max(|y_i|, |y5_i|)
        """
        scale = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(y5))
        return float(np.sqrt(np.mean(((y5 - y4) / scale) ** 2)))

    def step_size(self, dt: float, err: float) -> float:
        """
        dt_new = dt * clip(safety * err^(-1/5), fac_min, fac_max)
        """
        if err == 0.0:
            return dt * self.fac_max
        factor = self.safety * err ** (-0.2)
        return dt * min(self.fac_max, max(self.fac_min, factor))


@integrator("rk54")
def rk54(
    y0: np.ndarray,
    dynamics: Callable,
    times: np.ndarray,
    rtol: float = 1e-6,
    atol: float | np.ndarray = 1e-9,
    dt0: float = 1.0,
    dtmin: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Runge Kutta 5(4) integrator with adaptive step size.
    """
    t0, tf = times[0], times[-1]
    if tf < t0:
        raise ValueError("Final time tf must be greater than or equal to initial time t0.")
    if dt0 <= 0 or dtmin <= 0:
        raise ValueError("dt0 and dtmin must be positive.")

    max_steps = int(np.round((tf - t0) / dtmin)) + 1
    capacity = min(max_steps, max(1024, int(np.ceil((tf - t0) / max(dt0, dtmin))) + 16))

    times = np.zeros(capacity)
    states = allocate_solution(y0, capacity)

    t = 0.0
    tf_rel = tf - t0
    y = y0
    dt = dt0

    integrator = RungeKutta45(dynamics, rtol=rtol, atol=atol, dtmin=dtmin)
    k1: np.ndarray | None = None
    step_idx = 0

    while (t - tf_rel) < -1e-12 and step_idx < max_steps - 1:
        if t + dt > tf_rel:
            dt = tf_rel - t

        y5, y4, k1_next = integrator.step(t, y, dt, k1)
        err = integrator.error_norm(y, y5, y4)
        dt_new = integrator.step_size(dt, err)

        # Accept if scaled error is within tolerance or if step size is at minimum
        if err <= 1.0 or dt <= dtmin * 1.001:
            t += dt
            y = y5
            step_idx += 1
            # If the arrays are full double their size
            if step_idx >= capacity:
                new_capacity = min(max_steps, capacity * 2)
                new_times = np.zeros(new_capacity)
                new_times[:capacity] = times
                new_states = np.zeros((6, new_capacity), dtype=y0.dtype)
                new_states[:, :capacity] = states
                times = new_times
                states = new_states
                capacity = new_capacity
            times[step_idx] = t
            states[:, step_idx] = y
            k1 = k1_next.copy()  # copy, because k1_next is a view into integrator.k
        # On rejection keep k1: f(t, y) has not changed, so FSAL is still valid

        dt = max(dt_new, dtmin)

    return states[:, :step_idx + 1], times[:step_idx + 1] + t0

@integrator("rk4")
def rk4(
    y0: np.ndarray,
    dynamics: Callable,
    times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fixed-step 4th-order Runge-Kutta integrator.
    """
    N_steps = len(times)
    t = times

    y = allocate_solution(y0, len(t))

    integrator = RungeKutta45(dynamics)

    for i in range(1, N_steps):
        _, y[:, i], _ = integrator.step(t[i-1], y[:, i-1], t[i] - t[i-1], None) # Perform step, keep only the 4th-order solution

    return y, t
@integrator("rk5")
def rk5(
    y0: np.ndarray,
    dynamics: Callable,
    times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fixed-step 5th-order Runge-Kutta integrator.
    """
    N_steps = len(times)
    t = times

    y = allocate_solution(y0, len(t))

    integrator = RungeKutta45(dynamics)

    k1: np.ndarray | None = None

    for i in range(1, N_steps):
        y[:, i], _, k1 = integrator.step(t[i-1], y[:, i-1], t[i] - t[i-1], k1) # Perform step, keep only the 5th-order solution

    return y, t

