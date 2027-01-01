"""Tests for the Linden land-acquisition additions."""

from __future__ import annotations

import json

from app.analysis import place_context
from app.geo.boundary import BoundaryConversionError, convert_boundary_bytes
from app.reports.briefs import build_brief_pdf

POLYGON = {
    "type": "Polygon",
    "coordinates": [[[36.70, -1.32], [36.71, -1.32], [36.71, -1.31], [36.70, -1.31], [36.70, -1.32]]],
}


def test_kml_and_geojson_boundaries_convert():
    geojson = convert_boundary_bytes(
        json.dumps({"type": "Feature", "properties": {}, "geometry": POLYGON}).encode(),
        "site.geojson",
    )
    assert geojson["type"] == "Feature"

    kml = b'''<?xml version="1.0" encoding="UTF-8"?>
    <kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><Polygon>
    <outerBoundaryIs><LinearRing><coordinates>36.70,-1.32 36.71,-1.32 36.71,-1.31 36.70,-1.31 36.70,-1.32</coordinates></LinearRing>
    </outerBoundaryIs></Polygon></Placemark></Document></kml>'''
    converted = convert_boundary_bytes(kml, "site.kml")
    assert converted["type"] == "FeatureCollection"
    assert converted["features"][0]["geometry"]["type"] == "Polygon"


def test_upload_rejects_unsupported_format():
    try:
        convert_boundary_bytes(b"hello", "site.txt")
    except BoundaryConversionError as exc:
        assert "Unsupported" in str(exc)
    else:
        raise AssertionError("expected BoundaryConversionError")


def test_place_context_counts_bands_and_roads(monkeypatch):
    monkeypatch.setattr(
        place_context,
        "_query_places",
        lambda bbox: [
            {"name": "Karen School", "basic_category": "school", "taxonomy": None, "confidence": 0.9, "lon": 36.703, "lat": -1.315},
            {"name": "Karen Hospital", "basic_category": "hospital", "taxonomy": None, "confidence": 0.9, "lon": 36.72, "lat": -1.32},
            {"name": "Cafe", "basic_category": "cafe", "taxonomy": None, "confidence": 0.9, "lon": 36.705, "lat": -1.315},
        ],
    )
    monkeypatch.setattr(
        place_context,
        "_query_roads",
        lambda bbox: [
            {
                "class": "primary",
                "geometry": {"type": "LineString", "coordinates": [[36.69, -1.32], [36.695, -1.32]]},
            }
        ],
    )
    result = place_context.place_context(POLYGON)
    assert result["status"] == "ok"
    groups = result["summary"]["groups"]
    assert groups["education"]["count"] == 1
    assert groups["healthcare"]["count"] == 1
    assert groups["food_and_drink"]["count"] == 1
    assert result["summary"]["access"]["nearest_major_road"]["class"] == "primary"
    assert result["source"]["places"]["release"] == place_context.OVERTURE_RELEASE
    assert "CDLA-Permissive-2.0" in result["source"]["places"]["licence"]


def test_location_and_landowner_briefs_are_pdf():
    context = {
        "available": True,
        "bands_km": [2, 5, 10],
        "summary": {
            "groups": {
                "education": {"label": "Education", "count": 1, "within_boundary": 0, "bands": {"2": 1, "5": 1, "10": 1}, "nearest": [{"name": "Karen School", "distance_km": 0.2}]}
            },
            "access": {"nearest_major_road": {"class": "primary", "distance_km": 0.4}, "major_road_km_within_5km": 2.0, "major_road_km_within_10km": 5.0},
        },
        "limits": ["Coverage varies."],
        "source": {"places": {"release": "2026-12-16.0"}},
    }
    pdf = build_brief_pdf("location", context, brand={"name": "Linden Africa", "accent": "#5B1A2B"}, meta={"prepared_for": "Linden Africa"})
    assert pdf.startswith(b"%PDF")

    summary = {
        "dem": {"terrain_type": "gently rolling", "robust_range_m": 60, "p05": 1200, "p95": 1260},
        "landcover": {"dominant_class": "Trees", "dominant_percentage": 42, "classes": {"Trees": 42, "Crops": 30}},
        "ndvi": {"mean": 0.51, "scene_count": 4},
        "confidence": {"rows": [{"label": "Boundary", "grade": "high", "reasons": ["Valid polygon."]}]},
    }
    brief = build_brief_pdf("landowner", summary, brand={"name": "Linden Africa", "accent": "#5B1A2B"}, meta={"area_ha": 190})
    assert brief.startswith(b"%PDF")
