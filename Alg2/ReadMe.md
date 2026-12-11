# FMCP: real-world experiments

This folder implements our FMCP method (Algorithm 2 of the paper) and competing conformal prediction methods using a distributional random forest.

## Installation

```bash
pip install -r requirements.txt
pip install tqdm
```

## Run experiments

From this folder:

```bash
python time_runner.py
```

Configure datasets, partitions, seeds, and model settings in `config.py`.

Results are saved in `FMCP_Results/timing/`. They include coverage, prediction-set volumes, balance, and calibration and test runtimes. Test runtime includes volume computation; model fitting is excluded from these method runtimes.

