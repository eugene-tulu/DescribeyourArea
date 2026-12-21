"""One declaration per capability, and the answer to "what kind of number is this".

This module exists because the same question was being answered in six places
with five different answers. The resolution of ERA5 was ``27.8``, hardcoded in
``indicators.py`` while ``rainfall.py`` held ``ERA5_GRID_DEGREES`` and computed
it properly. The land-cover memory budget was defined twice with different
defaults. ``PIXEL_BUDGET`` was defined and never read. MODIS's native
resolution was 231.7 in the series path and 250 in the sensor registry, because
the sinusoidal grid really is 231.7 and the label says 250.

The cost of that is not tidiness. It is that a product's properties -- its
resolution, its latency, the area over which its measure means anything -- are
exactly the things a user needs in order to decide whether to believe a number,
and they were scattered through arithmetic.

So: declare once, derive everywhere. ``/version`` publishes this, the client can
render it, and adding a product is an entry here rather than a constant, a card,
a route and a branch.

Two properties are load-bearing and were previously implicit:

``meaningful_area_km2``
    The range over which the measure says something about the thing asked about.
    Distinct from the *affordable* range, which is a property of this server.
    ERA5 is the sharp case: at 0.25 degrees the measure is meaningful from
    roughly one cell upward, and below about 28 km2 the "area mean" is a single
    cell that says the same thing about a 10 km2 paddock and a 600 km2 landscape.

``latency_days``
    How old the newest available observation is. Four products currently sit in
    one row and are six months apart, and nothing said so.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

# Evidence classes. The vocabulary is deliberately four and does not grow:
# a number without a stated kind is an assertion pretending to be a measurement.
OBSERVED = "observed"    # a product of a sensor, as published
DERIVED = "derived"      # an index or statistic computed from a product
MODELLED = "modelled"    # a model output, even one that assimilates observations

# Cost classes decide routing, not presentation. "live" answers inside a request;
# "computed" is a queued job. The question layer picks from these, so a user
# asking for a series and a user asking for a current state do not have to know
# which products happen to be slow.
#
# A product may serve *both*, and most of them do. NDVI answers live for a small
# area and is queued by the worker for a large one, because the area, not the
# product, decides whether the pixels fit in a request. So this is a set, not a
# flag: a single class would force the question layer to hard-code the exception.
LIVE = "live"
COMPUTED = "computed"


@dataclass(frozen=True)
class Product:
    """Everything that is true of a capability regardless of where it runs."""

    key: str
    """The stable id the API and client use. Never a display string."""

    label: str
    """What the reader calls it. Appears on a card."""

    measure: str
    """What is actually quantified, independent of the product that provides it.

    This is the field that makes products substitutable. Rainfall from ERA5 and
    rainfall from a 0.05 degree satellite-gauge blend are the same ``measure``
    with different values for resolution, latency and evidence, which is why one
    could replace the other without a new card.
    """

    units: str
    native_resolution_m: Optional[float] = None
    native_grid_degrees: Optional[float] = None
    meaningful_min_km2: Optional[float] = None
    meaningful_max_km2: Optional[float] = None
    latency_days: Optional[str] = None
    """A range, honestly, where it varies by update cadence: "1-2" for a monthly
    product or "0-1" for a daily one. A single integer here would be a claim
    about a cadence that does not exist."""

    evidence: str = OBSERVED
    cost: tuple[str, ...] = (LIVE,)
    seconds_per_month: Optional[float] = None
    """Measured wall-clock per month read for a queued series, on this host's
    predecessor. None where the product is answered live and has no series to
    wait for. This is a property of the product and the host, not of the area --
    cost here is request latency, not pixels -- so it belongs beside the rest of
    the declaration rather than in a cost table kept separately.

    ERA5 reads a whole time series from one asset and is fast per month.
    CHIRPS is a separate object per month and is not: measured at 1.04 s a month
    with eight concurrent reads, against ERA5's fraction of that. A CHIRPS job
    shown with ERA5's estimate promised 24 seconds and took 17 minutes.
    """
    source: str = ""
    doi: Optional[str] = None
    license: str = "CC-BY-4.0"
    license_url: Optional[str] = None
    version: Optional[str] = None
    attribution: Optional[str] = None
    reference_period: Optional[dict] = None
    caveats: tuple[str, ...] = field(default_factory=tuple)
    fails_with: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    """Conditions and the reason given, so a refusal is never a bare failure."""

    def costs(self) -> tuple[str, ...]:
        """The ways this product can be served, in a stable order."""
        return tuple(c for c in (LIVE, COMPUTED) if c in self.cost)

    def resolution_km(self) -> Optional[float]:
        if self.native_grid_degrees is not None:
            return round(self.native_grid_degrees * 111.32, 1)
        if self.native_resolution_m is not None:
            return round(self.native_resolution_m / 1000.0, 3)
        return None

    def describe(self) -> dict:
        """The published form. A partner reads this; it should be self-contained."""
        return {
            "key": self.key,
            "label": self.label,
            "measure": self.measure,
            "units": self.units,
            "native_resolution_m": self.native_resolution_m,
            "native_grid_degrees": self.native_grid_degrees,
            "resolution_km": self.resolution_km(),
            "meaningful_area_km2": (
                None if self.meaningful_min_km2 is None and self.meaningful_max_km2 is None
                else [self.meaningful_min_km2, self.meaningful_max_km2]
            ),
            "latency_days": self.latency_days,
            "evidence": self.evidence,
            "cost": list(self.costs()),
            "seconds_per_month": self.seconds_per_month,
            "product": self.key,
            "source": self.source,
            "version": self.version,
            "doi": self.doi,
            "license": self.license,
            "licence": self.license,
            "license_url": self.license_url,
            "attribution": self.attribution,
            "reference_period": self.reference_period,
            "caveats": list(self.caveats),
        }


# --- the products -----------------------------------------------------------
#
# Each entry's caveat is the honest version, not the reassuring one. The
# resolution ladder and the honesty copy already existed in main.py and
# sensors.py; this is those strings in one place, and deleting them from there
# changes what a user is told.

ELEVATION = Product(
    key="dem",
    label="Elevation",
    measure="surface_elevation",
    units="m",
    native_resolution_m=30.0,
    meaningful_min_km2=0.01,
    meaningful_max_km2=None,
    latency_days=None,
    evidence=OBSERVED,
    cost=(LIVE, COMPUTED),
    source="Copernicus DEM GLO-30 (30 m, TanDEM-X)",
    doi="10.5270/ESA-copdem-glo",
    caveats=(
        "An observed product, not a field measurement of this polygon.",
        "A continuous elevation range is reported as three words -- flat, "
        "moderately undulating, or highly variable. The underlying range is "
        "reported to a tenth of a metre, which is a tenth of a pixel, so the "
        "banding is the honest summary and the number beneath it is not.",
        "Produced using Copernicus WorldDEM-30 \u00a9 DLR e.V. 2010-2014 and "
        "\u00a9 Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS "
        "by the European Union and ESA; all rights reserved.",
    ),
    fails_with=(
        ("elevation_unavailable", "No elevation data covers this area."),
        ("no_valid_elevation_pixels", "Elevation exists for the region but not "
                                       "inside the boundary."),
    ),
)

LANDCOVER = Product(
    key="landcover",
    label="Land cover",
    measure="land_cover_share",
    units="%",
    native_resolution_m=10.0,
    meaningful_min_km2=0.01,
    meaningful_max_km2=1000.0,
    latency_days=None,
    evidence=OBSERVED,
    cost=(LIVE, COMPUTED),
    source="Esri 10 m Land Cover (Impact Observatory, Sentinel-2)",
    doi="10.5061/DZYR-JMP",
    license="CC-BY-4.0",
    caveats=(
        "An annual classification, so it reflects the year, not a scene.",
        "Each map is a composite of land-cover predictions for 9 classes. "

        "At 10 m this is the only module whose memory genuinely grows with area, "
        "so it has the largest budget of the four.",
        "Known gap: this reader takes its tiles at native resolution and does not "
        "decimate, so a large area queued for land cover is still read at 10 m. "
        "The resolution ladder applies to vegetation and not to this, and the "
        "interface says so rather than offering a coarser read that does not "
        "happen. Measured: 1,205 MB at 5,500 km2, which is why it is the product "
        "that sets the request budget.",
        "Accuracy is reported as an assessed average of over 75% per map.",
    ),
    fails_with=(
        ("landcover_unavailable", "No land-cover data covers this area."),
        ("landcover_area_exceeded",
         "Too large to read at 10 m on this server. Draw a smaller boundary, or "
         "process the area offline, which reads the same product more coarsely."),
    ),
)

# The Esri / Impact Observatory 9-class vocabulary, as published for
# `io-lulc-annual-v02`. Values 3 and 6 are unused in the 9-class schema.
# This table owns the class labels; a renderer must not hand-copy them.
LULC_CLASS_LABELS: dict[int, str] = {
    1: "Water",
    2: "Trees",
    4: "Flooded Vegetation",
    5: "Crops",
    7: "Built Area",
    8: "Bare Ground",
    9: "Snow/Ice",
    10: "Clouds",
    11: "Rangeland",
}

LANDCOVER_HISTORY = Product(
    key="landcover_history",
    label="Land cover history",
    measure="land_cover_share",
    units="%",
    native_resolution_m=10.0,
    meaningful_min_km2=0.01,
    meaningful_max_km2=1000.0,
    latency_days=None,
    evidence=OBSERVED,
    cost=(LIVE, COMPUTED),
    source="Esri 10 m Land Cover (Impact Observatory, Sentinel-2)",
    doi="10.5061/DZYR-JMP",
    caveats=(
        "Per-year classifications, so the timeseries is a list of annual maps.",
        "A 10-year request reads 10 years of 10 m tiles; cost is per-year, not per-request.",
    ),
    fails_with=(
        ("landcover_unavailable", "No land-cover data covers this area."),
        ("landcover_area_exceeded",
         "Too large to read at 10 m on this server. Draw a smaller boundary, or "
         "process the area offline, which reads the same product more coarsely."),
    ),
)

VEGETATION = Product(
    key="ndvi",
    label="Vegetation",
    measure="vegetation_index",
    units="NDVI",
    native_resolution_m=None,        # varies by the sensor the ladder picks
    meaningful_min_km2=0.01,
    meaningful_max_km2=2000.0,
    latency_days="2-16",
    evidence=DERIVED,
    cost=(LIVE, COMPUTED),
    source="Landsat C2 L2, Sentinel-2 L2A or MODIS MOD13Q1, chosen per area",
    doi=None,
    caveats=(
        "An index derived from a surface-reflectance product, not a direct "
        "measurement of vegetation.",
        "A persistently cloudy area reads low. A figure below roughly 0.2 should "
        "be read as uncertain rather than as bare ground, and said so in "
        "anything assessment-facing.",
        "The resolution reported is the one actually read, not the one asked "
        "for: a 250 m product cannot be resampled to 20 m without inventing "
        "detail.",
    ),
    fails_with=(
        ("no_valid_ndvi_pixels",
         "Every candidate scene was flagged cloud, shadow or snow over the "
         "area, so no vegetation value is reported rather than reporting cloud."),
        ("sensor_archive_too_short",
         "The requested window starts before this sensor's archive does."),
        ("busy", "Vegetation analysis is busy. Terrain and land cover are "
                 "unaffected; retry shortly for a vegetation value."),
    ),
)

RAINFALL = Product(
    key="rainfall",
    label="Rainfall",
    measure="precipitation_total",
    units="mm",
    native_resolution_m=None,
    native_grid_degrees=0.25,
    # One cell, computed rather than remembered: 0.25 deg is 27.8 km on a side,
    # 774 km2 at the latitude this product is served for. It is seven times the
    # 100 km2 synchronous cap, which is the whole problem in one number -- every
    # area a user can analyse live is described by exactly one cell.
    meaningful_min_km2=774.0,
    meaningful_max_km2=None,
    latency_days="45-90",
    evidence=MODELLED,
    cost=COMPUTED,
    # 24 s for 195 months, one asset read for the whole series.
    seconds_per_month=0.12,
    source="ERA5 reanalysis, 0.25° (~27.8 km), Earthmover Icechunk edition",
    version="ERA5 (Earthmover Icechunk edition, 0.25° hourly reanalysis)",
    doi="10.24381/cds.adbb2d47",
    license="CC-BY-4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/",
    attribution=(
        "ERA5 hourly data on single levels from 1940 to present, Copernicus Climate "
        "Change Service Climate Data Store. https://doi.org/10.24381/cds.adbb2d47. "
        "Analysis-ready edition: Earthmover Icechunk ERA5, CC-BY 4.0, "
        "https://registry.opendata.aws/earthmover-era5/"
    ),
    reference_period={"start": "1991-01-01", "end": "2020-12-31", "standard": "WMO 1991-2020 normal"},
    caveats=(
        "A reanalysis: modelled output that assimilates observations, not a "
        "gauge reading. Treat a value near a threshold as uncertain.",
        "This is a landscape-to-regional product, not a field survey. At 0.25 "
        "degrees a study area smaller than one cell is described by that cell, "
        "which then says the same thing about a 10 km2 paddock and a 600 km2 "
        "landscape. The cell count travels with every result for that reason.",
        "Assignment is nearest-cell, not an area-weighted integral.",
        "ERA5 is the explicit alternative and the automatic fallback where CHIRPS "
        "v3.0 is unavailable or the boundary lies outside its 60°N–60°S domain.",
    ),
    fails_with=(
        ("not_computed", "No series has been processed for this boundary yet. "
                         "It is computed offline because a single grid cell takes "
                         "about 20 seconds to read, longer than a whole request."),
    ),
)

VEGETATION_SERIES = Product(
    key="vegetation_series",
    label="Vegetation series",
    measure="vegetation_index",
    units="NDVI",
    native_resolution_m=231.7,       # the MODIS sinusoidal grid, not the 250 m label
    meaningful_min_km2=1.0,
    meaningful_max_km2=None,
    latency_days="30-60",
    evidence=DERIVED,
    cost=(COMPUTED,),
    # Read from the same environment knob the series module reads, rather than
    # importing it. vegetation_series imports main, which imports this module, so
    # reaching into it at import time is a circular import that AttributeErrors
    # whenever this module is loaded first -- which is how the cost tests and the
    # tools both load it. The default is stated once here and mirrored there, so
    # the published cost and the one an estimate uses cannot drift apart.
    seconds_per_month=float(os.getenv("VEG_SECONDS_PER_READ", "0.25")),
    source="MODIS MOD13Q1 (250 m label, 231.7 m grid), 16-day",
    doi="10.5067/MODIS/MOD13Q1.061",
    caveats=(
        "An index derived from a surface-reflectance product, not a direct "
        "measurement of vegetation.",
        "Co-variation with rainfall is not attribution. Vegetation responds to "
        "rainfall with a lag that varies by season, and in semi-arid rangeland "
        "water is not always the limiting factor.",
        "MOD13Q1 begins in 2000-02, so the normal is formed from the years that "
        "exist rather than labelled 1991-2020.",
    ),
    fails_with=(
        ("no_modis_imagery", "No MODIS imagery covers this area for the period."),
    ),
)

# The second producer of `precipitation_total`. Two products in one measure is
# what makes the choice meaningful rather than a preference: a reader can see
# both, and the difference between them is the useful part.
RAINFALL_CHIRPS = Product(
    key="chirps",
    label="Rainfall (CHIRPS v3.0)",
    measure="precipitation_total",
    units="mm",
    native_grid_degrees=0.05,
    # 0.05 deg is ~5.6 km, about 31 km2 at these latitudes, so unlike ERA5 the
    # measure is about a small area rather than a cell that contains one.
    meaningful_min_km2=1.0,
    meaningful_max_km2=None,
    latency_days="1-30",
    evidence=OBSERVED,
    cost=(COMPUTED,),
    # Measured locally: a 10-year daily read for one CHIRPS grid cell took 17.8 s
    # (~0.15 s/month); a 3-degree block and the preliminary read push the planning
    # average to ~0.5 s/month. An estimate that understates the wait is the one
    # kind a reader cannot forgive.
    seconds_per_month=0.5,
    source="CHIRPS v3.0 (UCSB Climate Hazards Center, 0.05° daily, via dynamical.org)",
    version="3.0",
    doi="10.15780/G2JQ0P",
    license="CC-BY-4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/",
    attribution=(
        "UCSB Climate Hazards Center CHIRPS version 3.0 data processed by dynamical.org "
        "from the Climate Hazards Center data archive. Funk, C., Peterson, P., Harrison, L. et al. "
        "The Climate Hazards Center Infrared Precipitation with Stations, Version 3. "
        "Sci Data 13, 718 (2026), data https://doi.org/10.15780/G2JQ0P."
    ),
    reference_period={"start": "1991-01-01", "end": "2020-12-31", "standard": "WMO 1991-2020 normal"},
    caveats=(
        "A daily 0.05° (~5.6 km) satellite-and-gauge blend aggregated to monthly "
        "totals; an observed product, not a gauge at this site.",
        "Land only between 60°N and 60°S. A boundary outside that domain falls "
        "back to ERA5 and says so.",
        "Final data begin in 1981 and are published monthly; preliminary months "
        "(2025–present) are used only after the latest complete final month and "
        "are flagged. Provisional values may be revised.",
        "The 1991–2020 normal is computed from CHIRPS v3.0 final data only. A "
        "missing day or month is reported, never filled or partial-summed.",
        "Attribution: UCSB Climate Hazards Center CHIRPS version 3.0 data processed "
        "by dynamical.org, CC-BY-4.0, data doi:10.15780/G2JQ0P.",
    ),
    fails_with=(
        ("not_computed", "No CHIRPS v3.0 series has been processed for this boundary yet."),
        ("outside_domain", "Boundary extends outside CHIRPS v3.0's 60°N–60°S domain; ERA5 is used instead."),
    ),
)

PRODUCTS: dict[str, Product] = {
    p.key: p for p in (
        ELEVATION, LANDCOVER, LANDCOVER_HISTORY, VEGETATION, RAINFALL, RAINFALL_CHIRPS,
        VEGETATION_SERIES,
    )
}


def get(key: str) -> Optional[Product]:
    return PRODUCTS.get(key)


def describe_all() -> list[dict]:
    """Every product, published. Sorted so the output is diffable."""
    return [PRODUCTS[k].describe() for k in sorted(PRODUCTS)]


def measures() -> dict[str, list[str]]:
    """measure -> products providing it.

    The substitutability map. Two products in one list are interchangeable
    consumers of the same question, which is what makes "swap ERA5 for
    something at 0.05 degrees" a registry change rather than a rewrite.
    """
    out: dict[str, list[str]] = {}
    for product in PRODUCTS.values():
        out.setdefault(product.measure, []).append(product.key)
    return {k: sorted(v) for k, v in sorted(out.items())}
