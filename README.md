# RANGE-TS

An extension framework of RANGE to map potential energy surface with transition states. It uses a graph neural networks for transition state prediction, and reconstructs the energy landscape via connecting low-lying states by transition states.

A compact graph neural networks was parameterized using gas-phase dataset, followed by tuning using surface reaction dataset. 

Reference: Under review

## Installation

The Atomic Simulation Environment (ASE) package is required for structure manipulation. Pytorch is required for neural networks.

To install with `pip`, download the code, then go to the root directory and do: 
```bash
pip install .
```

## Usage

The main driver can be found at "driver_ts_search.py" under the exmaple directory, with inline explanation of the workflow. Usage examples and specific information are provided in the individual directories under "example".

## Acknowledgment

This work is supported by the U.S. Department of Energy, Office of Science, Office of Basic Energy Sciences, Chemical Sciences, Geosciences, and Biosciences Division, Catalysis Science Program. It is also supported by the U.S. Department of Energy, Energy Earthshot Research Center, Non-Equilibrium Energy Transfer for Efficient Reactions (NEETER) center. 

