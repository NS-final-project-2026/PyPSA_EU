# PyPSA_EU

Team project for the Numerical Simulation course, 2026.

## Project description

This repository contains the source code,
data processing scripts, and documentation
developed by our team.

## Team

NS Final Project 2026

## Network analysis

[`notebooks/network_analysis.ipynb`](notebooks/network_analysis.ipynb) adapts the
[original team notebook](https://colab.research.google.com/drive/1DddXr3J19tyjjRa5L_68tlzbyEWW1onp)
to the PyPSA-Eur v0.8 tables in `Data/`. It covers degree distributions,
connectivity, clustering, shortest paths, and bond percolation with message passing.

From the repository root, install the tested dependencies (Python 3.12):

```bash
python -m pip install -r requirements.txt
```

Open the notebook in Jupyter or PyCharm and run all cells. Set the kernel's working
directory to the repository root or `notebooks/`. The notebook reads the five CSV
tables directly; the previous `nodes.csv`, `edges.csv`, and `gprops.csv` exports
are not required. Field definitions are in [`Data/Describtion.md`](Data/Describtion.md).

Each connection row is one undirected edge; parallel rows are retained. The
`circuits` field does not create additional independently failing edges. In the
length-dependent model, transformers and converters always survive and their
connected buses are contracted; component fractions then refer to these groups.
Message passing gives an approximate topological percolation threshold, without
power-flow calculations or cascading failures. Methods follow
[Newman, *Message passing methods on complex networks*](https://arxiv.org/abs/2211.05054).
