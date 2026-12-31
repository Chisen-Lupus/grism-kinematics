"""Resolve SAPPHIRES source metadata and grism modules from local catalogs."""

import logging
import os

from astropy.io import fits

LOG = logging.getLogger(__name__)
LOG.addHandler(logging.NullHandler())

SPEC_CAT = "sapphires_edr_spec_cat.fits"
PHOT_CAT = "sapphires_edr_phot_cat.fits"

_CACHE = {}


def find_cat_dir(cat_dir=None):
    """Directory holding the two EDR catalogues."""
    if cat_dir is not None:
        candidates = [cat_dir]
    elif os.environ.get("SAPPHIRES_CAT_DIR"):
        candidates = [os.environ["SAPPHIRES_CAT_DIR"]]
    else:
        root = os.path.expanduser(os.environ.get("SAPPHIRES_EDR_DIR", "data"))
        candidates = [os.path.join(root, "sapphires_edr_catalogs")]
    for d in candidates:
        if os.path.exists(os.path.join(d, SPEC_CAT)):
            return d
    raise FileNotFoundError(
        f"could not find {SPEC_CAT} in any of {candidates}. Pass cat_dir= or set $SAPPHIRES_CAT_DIR."
    )


def _load(cat_dir, name):
    key = (os.path.abspath(cat_dir), name)
    if key not in _CACHE:
        path = os.path.join(cat_dir, name)
        _CACHE[key] = fits.getdata(path)
        LOG.debug(f"loaded {path}")
    return _CACHE[key]


def lookup_source(source_id, cat_dir=None, require_z=True):
    """
    RA/Dec/redshift for one source ID.

    Returns a dict with:
        id, ra, dec                  -- degrees
        zspec, zconf, nlines, name   -- None if the ID is not in the spec catalogue
        q_phot, pa_phot              -- axis ratio and orientation from the photometric
                                        catalogue's second moments, or None. A crude
                                        sanity check on a Sersic fit's `q`, not a
                                        substitute for one: it is unweighted, uses no
                                        PSF, and is measured on the detection image.
        in_spec_cat, in_phot_cat     -- bool

    require_z=True raises if the ID has no spectroscopic redshift.
    """
    cat_dir = find_cat_dir(cat_dir)
    source_id = int(source_id)
    out = {
        "id": source_id,
        "cat_dir": cat_dir,
        "ra": None,
        "dec": None,
        "zspec": None,
        "zconf": None,
        "nlines": None,
        "name": None,
        "q_phot": None,
        "pa_phot": None,
        "in_spec_cat": False,
        "in_phot_cat": False,
    }

    spec = _load(cat_dir, SPEC_CAT)
    hit = spec[spec["ID"] == source_id]
    if len(hit):
        r = hit[0]
        out.update(
            in_spec_cat=True,
            ra=float(r["RA"]),
            dec=float(r["DEC"]),
            zspec=float(r["zspec"]),
            zconf=float(r["zconf"]),
            nlines=int(r["nlines"]),
            name=str(r["name"]).strip(),
        )

    try:
        phot = _load(cat_dir, PHOT_CAT)
    except FileNotFoundError:
        phot = None
    if phot is not None:
        hit = phot[phot["ID"] == source_id]
        if len(hit):
            r = hit[0]
            out["in_phot_cat"] = True
            if out["ra"] is None:
                out["ra"], out["dec"] = float(r["RA"]), float(r["DEC"])
            a, b = float(r["semimajor_sigma"]), float(r["semiminor_sigma"])
            if a > 0:
                out["q_phot"] = b / a
            out["pa_phot"] = float(r["orientation"])

    if out["ra"] is None:
        raise KeyError(f"ID {source_id} is in neither {SPEC_CAT} nor {PHOT_CAT} under {cat_dir}")
    if require_z and out["zspec"] is None:
        raise KeyError(f"ID {source_id} has no spectroscopic redshift in {SPEC_CAT}")
    return out


SPEC1D_DIRNAME = "sapphires_edr_1d_spec"


def find_spec1d_dir(cat_dir=None):
    """Where the 1D spectra live, or None.

    Search both the catalog directory and its parent. The standard EDR
    layout stores 1D spectra alongside the catalog directory.
    """
    cat = cat_dir or find_cat_dir()
    tried = []
    for base in [cat, os.path.dirname(os.path.abspath(cat))]:
        path = os.path.join(base, SPEC1D_DIRNAME)
        if path in tried:
            continue
        tried.append(path)
        if os.path.isdir(path):
            return path
    LOG.warning(f"no {SPEC1D_DIRNAME}/ directory found; looked in {tried}")
    return None


def lookup_module(source_id, grism="R", filter="F444W", cat_dir=None):
    """
    Which NIRCam module a source was observed on, from the EDR 1D spectra.

    The cutouts carry no MODULE keyword, but spec_1d_M0416_<filter>_ID<n>_<R|C>.fits
    records N_A and N_B, the number of coadded exposures per module. Whichever is
    non-zero is the module. This matters: `module` selects the tracing and
    dispersion calibration tables, so guessing it wrong silently gives the wrong
    trace. Three of the seven sources are on B, not A.

    Returns 'A' or 'B', or None when no spectrum file exists.
    """
    spec_dir = find_spec1d_dir(cat_dir)
    if spec_dir is None:
        return None
    path = os.path.join(spec_dir, f"spec_1d_M0416_{filter}_ID{int(source_id)}_{grism}.fits")
    if not os.path.exists(path):
        LOG.warning(f"no 1D spectrum at {path}; cannot determine module")
        return None
    h = fits.getheader(path, 1)
    n_a, n_b = h.get("N_A", 0) or 0, h.get("N_B", 0) or 0
    if n_a == n_b:
        LOG.warning(f"ID{source_id} {grism}: N_A == N_B == {n_a}, module ambiguous")
        return None
    return "A" if n_a > n_b else "B"
