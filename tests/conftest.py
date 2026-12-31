"""Shared CPU thread limits and optional on-disk calibration and FITS data."""

import os
from pathlib import Path

import pytest

REPO = str(Path(__file__).resolve().parents[1])


@pytest.fixture(scope="session", autouse=True)
def _deterministic_cpu():
    """CPU, single thread: the likelihood must be reproducible to the bit for the
    golden comparisons, and scatter_add_ on CUDA is only deterministic by
    construction, not by default."""
    import torch

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="session")
def grism_cal():
    """Locate the WFSS calibration tables, or skip.

    Order: an explicit GRISM_CAL_DIR, then the sibling checkout layout that the
    scripts all assume. Nothing is hard-coded to a home directory.
    """
    for cand in (
        os.environ.get("GRISM_CAL_DIR"),
        os.path.join(os.path.dirname(REPO), "grism_cal"),
        "/data/grism_cal",
    ):
        if cand and os.path.isdir(cand):
            os.environ["GRISM_CAL_DIR"] = cand
            return cand
    pytest.skip("no grism calibration directory; set GRISM_CAL_DIR")
