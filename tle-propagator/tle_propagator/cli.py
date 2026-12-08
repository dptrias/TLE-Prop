"""
Command line interface for TLE propagator.
"""
import argparse
import sys
from pathlib import Path
from typing import NoReturn

import yaml

from .propagator.integrators import get_integrator_options
from .tle_propagator import Config, ForceModelConfig, TLEPropagator

VALID_INTEGRATORS = ("euler", "rk4", "rk5", "rk54")
VALID_FORCES = ("j2", "drag", "srp", "third_body")


def cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tle-propagator", description="TLE Propagator")

    # Input YAML
    parser.add_argument("-i", "--input_file", type=str, required=True, help="YAML input file")
    # Output parameters
    parser.add_argument("-o", "--output_dir", type=str, default="output", help="Output directory")
    parser.add_argument("--plot", action="store_true", help="Generate plots")

    return parser


def fail(message: str) -> NoReturn:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


def load_input(input_file: Path) -> dict:
    if not input_file.is_file():
        fail(f"Input file {input_file} does not exist or is not a file.")
    try:
        with open(input_file) as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        fail(f"could not parse YAML file. {e}")
    if not isinstance(data, dict):
        fail("YAML input must be a mapping with 'satellite' and 'propagation' sections.")
    return data


def load_tle(satellite: dict, base_dir: Path) -> list[str]:
    tle_file = satellite.get("tle_file")
    norad_id = satellite.get("norad_id")

    # If both are given, the local file takes precedence
    if tle_file is not None:
        path = Path(tle_file)
        if not path.is_absolute() and not path.exists():
            path = base_dir / path  # also try relative to the YAML location
        if not path.is_file():
            fail(f"TLE file {tle_file} does not exist or is not a file.")
        with open(path) as f:
            return f.read().splitlines()

    if norad_id is not None:
        from .utils import request_tle
        try:
            return request_tle(str(norad_id))
        except Exception as e:
            fail(f"could not retrieve TLE data. {e}")

    fail("'satellite' section needs either 'tle_file' or 'norad_id'.")


def to_number(key: str, value):
    try:
        if isinstance(value, list):
            return [float(v) for v in value]
        return float(value)
    except (TypeError, ValueError):
        fail(f"integrator option '{key}' must be a number or a list of numbers.")


def load_integrator_options(prop: dict, integrator: str) -> dict:
    opts = prop.get("integrator_options") or {}
    if not isinstance(opts, dict):
        fail("'integrator_options' must be a mapping.")

    # Allowed keys come from the integrator's own function signature
    allowed = get_integrator_options(integrator)
    unknown = set(opts) - allowed
    if unknown:
        fail(
            f"'{integrator}' does not accept: {', '.join(sorted(unknown))}. "
            f"Allowed: {', '.join(sorted(allowed)) or 'none'}."
        )
    return {key: to_number(key, value) for key, value in opts.items()}


def load_propagation(data: dict) -> tuple[tuple[float, float, float], str, dict, ForceModelConfig]:
    prop = data.get("propagation")
    if not isinstance(prop, dict):
        fail("missing 'propagation' section in input file.")

    # Times
    try:
        ti = float(prop["start_time"])
        tf = float(prop["end_time"])
        dt = float(prop["time_step"])
    except KeyError as e:
        fail(f"missing {e} in 'propagation' section.")
    except (TypeError, ValueError):
        fail("'start_time', 'end_time' and 'time_step' must be numbers.")
    if dt <= 0:
        fail("'time_step' must be positive.")
    if tf <= ti:
        fail("'end_time' must be greater than 'start_time'.")

    # Integrator and its optional parameters
    integrator = str(prop.get("integrator", "rk4")).lower()
    if integrator not in VALID_INTEGRATORS:
        fail(f"unknown integrator '{integrator}'. Options: {', '.join(VALID_INTEGRATORS)}.")
    options = load_integrator_options(prop, integrator)

    # Force model
    fm = prop.get("force_model") or {}
    if not isinstance(fm, dict):
        fail("'force_model' must be a mapping.")
    unknown = set(fm) - set(VALID_FORCES)
    if unknown:
        fail(f"unknown force model entries: {', '.join(sorted(unknown))}. Options: {', '.join(VALID_FORCES)}.")
    if not all(isinstance(v, bool) for v in fm.values()):
        fail("'force_model' entries must be true or false.")

    return (ti, tf, dt), integrator, options, ForceModelConfig(**fm)


def main() -> None:
    parser = cli_parser()
    args = parser.parse_args()

    input_file = Path(args.input_file)
    data = load_input(input_file)

    satellite = data.get("satellite")
    if not isinstance(satellite, dict):
        fail("missing 'satellite' section in input file.")

    times, integrator, integrator_options, force_model = load_propagation(data)
    tle = load_tle(satellite, input_file.parent)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tle_propagator = TLEPropagator(
        tle=tle,
        config=Config(
            output_dir=output_dir,
            times=times,
            integrator=integrator,
            integrator_options=integrator_options,
            force_model=force_model,
            plot=args.plot,
        ),
    )
    try:
        tle_propagator.run()
    except Exception as e:
        raise RuntimeError("Failure in TLE propagation.") from e


if __name__ == "__main__":
    main()