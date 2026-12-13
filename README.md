# MICROSIM: Michigan Chronic Disease Simulation

This is the broad framework for representing a representative population and modeling individual cardiovascular risk factors, outcomes and cognition.

## Development Quickstart
This section assumes you have Python 3.9+ with `pip` installed. You will also need to [install `poetry`](https://poetry.eustace.io/docs/#installation) to install dependencies, run development commands, and build the package.

For a more gentle introduction, try the [installation guide](docs/INSTALL.md).

First, clone this GitHub repository using your method of choice. Then, to create a development virtualenv and install development dependencies, run:
```
poetry install
```

This project uses `ruff` for linting and formatting, and `unittest` for testing. Each of these tools have Poetry scripts for convenience:
```
poetry run lint  # lint with ruff
poetry run format  # format with ruff
poetry run test  # run tests
```

## Running on the Ohio Supercomputer Center
See [docs/OSC.md](docs/OSC.md) for how to submit simulations there.

## Known issues
[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) lists what is known to be off, what was left on purpose, and what is planned.
