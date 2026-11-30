# Running the Combined Estimator

This example demonstrates estimating several geological domains in a single Evo Compute job using the Evo Python SDK:

1. **Load downhole assay data** as PointSets
2. **Load variogram models** for spatial correlation
3. **Define a domain estimator** for each geological domain on the block model
4. **Run the combined estimator**, which evaluates every domain independently and writes all results to the block model in one update

## Overview

The combined estimator task (`geostatistics/combined-estimator`) aggregates independently configured estimators. Each `DomainEstimator` has:

- A unique **name**, recorded per block in the `estimated_by` category attribute
- A **filter** selecting its blocks on the target (for example, `GM in ["LMS1"]`)
- **Parameters** for a single kriging, IDW or KNN method, or a list of `EstimationPass` objects for multi-pass fallback

In this notebook:

- **LMS1** uses multi-pass estimation: kriging with a tight search, kriging with a wider search, then IDW to fill remaining blocks
- **LMS2** and **LMS3** each use their own separate kriging estimator

## Combined Estimator Task

All outputs are published together in a single block model version:

- `target` — the combined estimate
- `estimated_by` — the name of the domain estimator that estimated each block, blank where unestimated
- `pass_index` (optional) — the winning multi-pass pass, or -1 for other or unestimated blocks
- `diagnostics` (optional) — kriging diagnostics, populated only where a kriging method won; requires at least one domain that uses kriging

Domains are evaluated independently in parallel. Where domains overlap, the first finite estimate in estimator order wins. Every output is fully overwritten, so blocks outside all domains are left blank even when updating existing attributes.

## Requirements

- Python 3.10+
- Seequent account with Evo entitlement
- Evo application credentials (client ID and redirect URL)
- The sample PointSets, variograms and block model used by the [multi-pass estimation](../running-multi-pass-estimation/) example

## Quick Start

1. Open `running-combined-estimator.ipynb` in Jupyter
2. Update the `client_id` and `redirect_url` with your Evo app credentials
3. Run the cells to define the domain estimators and run the combined estimator
