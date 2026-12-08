# TLE-Prop

TLE-based orbit propagation tool developed in Python for the Practical Astrodynamics course (AE4894) of the MSc in Aerospace Engineering at TU Delft.

## Installation

Clone the repository and create a Python virtual environment inside the project directory:

```bash
python -m venv .venv
```

Activate the environment (assuming you are using a Unix-like shell):

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the tool from the repository directory using:

```bash
tle-prop -i input.yml -o output_dir --plot
```

Where:
- `-i`, `--input`: Path to the input YAML configuration file.
- `-o`, `--output`: Output directory for the generated results.
- `--plot`: Enables plot generation.

## Configuration

An example input file (`input.yml`) is included in the repository. It contains the available configuration options and their expected format.