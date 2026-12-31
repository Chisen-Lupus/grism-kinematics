"""Check source configuration against user-supplied catalogs."""

import glob
import os

import pytest
import yaml

from dingo.config import DATA_DIR

CONFIGS = sorted(glob.glob(os.path.join(DATA_DIR, "*", "config_kinematics*.yaml")))


@pytest.fixture(scope="module")
def catalogs():
    cat = pytest.importorskip("dingo.imaging.catalogs")
    try:
        cat.find_cat_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    return cat


@pytest.mark.parametrize("cfg_path", CONFIGS, ids=lambda p: os.path.basename(os.path.dirname(p)))
def test_config_matches_the_catalogue(catalogs, cfg_path):
    """z and position must come from the EDR catalogue, not from a copied file.

    The redshift matters twice over: it sets the observed wavelength, and the
    cutout position is derived from it, so a wrong z moves the cutout as well as mis-scaling the velocities.
    """
    s = yaml.safe_load(open(cfg_path))["summary"]
    sid = int("".join(c for c in s["name"] if c.isdigit()))
    rec = catalogs.lookup_source(sid)
    assert rec["in_spec_cat"], f"{sid} is not in the spectroscopic catalogue"
    assert s["z"] == pytest.approx(rec["zspec"], abs=1e-4), "redshift differs from the catalogue"
    assert s["ra"] == pytest.approx(rec["ra"], abs=3e-5), "RA differs from the catalogue"
    assert s["dec"] == pytest.approx(rec["dec"], abs=3e-5), "Dec differs from the catalogue"


def test_lookup_source_rejects_an_unknown_id(catalogs):
    with pytest.raises(Exception):
        catalogs.lookup_source(999999999, require_z=True)
