"""
TLE Propagator module using SGP4 algorithm.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sgp4.api import Satrec
from sgp4.earth_gravity import wgs84  # Required for TLE format checking
from sgp4.io import twoline2rv  # Required for TLE format checking

from .orbit_plotter import (plot_kepler_grouped, plot_pos_vel)
from .propagator.force_models import ForceModel
from .propagator.propagator import PropagationResult, Propagator


@dataclass
class ForceModelConfig:
    j2: bool = True
    drag: bool = False
    srp: bool = False
    third_body: bool = False

@dataclass
class Config:
    output_dir: Path
    times: tuple[float, float, float]  # (ti, tf, dt) in seconds
    integrator: str = "rk4"
    integrator_options: dict = field(default_factory=dict)
    force_model: ForceModelConfig = field(default_factory=ForceModelConfig)
    plot: bool = False
class TLEPropagator:
    """
    Encapsulate tle-prop behaviors.

    Attributes:
        cfg: Configuration object.
        tle_data: List of two-line element raw data.
        satellite: Satrec object inhereted from sgp4.api.
        time: Time vector relative to TLE epoch (seconds).
        epochs: List of Epoch objects corresponding to time vector.
        orbit: Orbit object containing position and velocity vectors.
        plots: Generated plot file paths.
    """
    cfg: Config
    tle_data: list[str]                 
    propagator: Propagator       
    propagations: dict[str, PropagationResult] = {}
    plots: list[Path] = []        
    answers: dict = {}

    def __init__(
        self, 
        tle: list[str], 
        config: Config
    ) -> None:    
        self.tle_data = tle
        self.cfg = config        

    def run(self) -> None:
        """Orchestration of the module."""
        # Parse TLE data and initialize Satrec object
        assert twoline2rv(self.tle_data[1], self.tle_data[2], wgs84)
        self.satellite = Satrec.twoline2rv(self.tle_data[1], self.tle_data[2])

        t_vec =  np.linspace(
                    self.cfg.times[0],
                    self.cfg.times[1],
                    int(np.round((self.cfg.times[1]-self.cfg.times[0])/self.cfg.times[2])) + 1
                )

        self.propagator = Propagator(sat = self.satellite)

        # SGP4 propagation
        self.propagations["sgp4"] = (
            self.propagator.propagate_sgp4( 
                times = t_vec
            )
        )
        state0_sgp4 = np.hstack((
            self.propagations["sgp4"].orbit.pos.coords[:,0],
            self.propagations["sgp4"].orbit.vel.coords[:,0]
        ))

        # Force model definition
        force_model = ForceModel(
            satrec = self.satellite,
            j2 = self.cfg.force_model.j2,
            drag = self.cfg.force_model.drag,
            srp = self.cfg.force_model.srp,
            third_body = self.cfg.force_model.third_body
        )
        # Integrated orbit
        self.propagations["integrated"] = (
            self.propagator.propagate_int_fm(
                integrator = self.cfg.integrator,
                force_model = force_model,
                state0 = state0_sgp4,
                times = t_vec,
                **self.cfg.integrator_options,
            )
        )

        # Reference SGP4 orbit for comparison
        self.propagations["sgp4_ref"] = (
            self.propagator.propagate_sgp4( 
                times = self.propagations["integrated"].times
            )
        )

        if self.cfg.plot:
            self.plots.extend(
                plot_pos_vel(
                    time = self.propagations["integrated"].times,
                    orbit = self.propagations["integrated"].orbit,
                    sat_id = self.satellite.satnum, 
                    output_dir = self.cfg.output_dir,
                )
            )
            self.propagations["integrated"].orbit.compare_orbit(self.propagations["sgp4_ref"].orbit)
            self.plots.extend(
                plot_pos_vel(
                    time = self.propagations["integrated"].times,
                    orbit = self.propagations["integrated"].orbit,
                    sat_id = self.satellite.satnum, 
                    output_dir = self.cfg.output_dir,
                    residual = True
                )
            )
            self.plots.append(
                plot_kepler_grouped(
                    time = self.propagations["integrated"].times,
                    kepler = self.propagations["integrated"].orbit.kepler,
                    sat_id = self.satellite.satnum,
                    output_dir = self.cfg.output_dir
                )
            )