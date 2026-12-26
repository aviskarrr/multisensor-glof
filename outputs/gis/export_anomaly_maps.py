from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "gis"
INVENTORY = ROOT / "data" / "raw" / "lake_inventory_5districts" / "GEE" / "glaciers_clipped.shp"
EXPECTED_LAKES = 494
FIELDS = {
    "mean_anomaly_percentile": "mean_pct",
    "p95_anomaly_percentile": "p95_pct",
    "high_anomaly_months": "high_mon",
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def make_qml(path: Path) -> None:
    """Write a QGIS graduated renderer with identical fixed classes."""
    root = ET.Element("qgis", {"version": "3.40.0", "styleCategories": "AllStyleCategories"})
    renderer = ET.SubElement(
        root,
        "renderer-v2",
        {
            "type": "graduatedSymbol",
            "attr": "mean_pct",
            "graduatedMethod": "GraduatedColor",
            "symbollevels": "0",
            "enableorderby": "0",
        },
    )
    ranges = ET.SubElement(renderer, "ranges")
    classes = [
        (0.0, 45.0, "<45", "#ffffb2"),
        (45.0, 50.0, "45–50", "#fecc5c"),
        (50.0, 55.0, "50–55", "#fd8d3c"),
        (55.0, 60.0, "55–60", "#f03b20"),
        (60.0, 100.0, "≥60", "#bd0026"),
    ]
    for i, (lower, upper, label, color) in enumerate(classes):
        ET.SubElement(
            ranges,
            "range",
            {
                "lower": str(lower),
                "upper": str(upper),
                "label": label,
                "symbol": str(i),
                "render": "true",
            },
        )

    symbols = ET.SubElement(renderer, "symbols")
    for i, (_, _, _, color) in enumerate(classes):
        symbol = ET.SubElement(
            symbols,
            "symbol",
            {
                "type": "marker",
                "name": str(i),
                "alpha": "1",
                "clip_to_extent": "1",
                "force_rhr": "0",
            },
        )
        layer = ET.SubElement(
            symbol,
            "layer",
            {"class": "SimpleMarker", "enabled": "1", "pass": "0"},
        )
        options = ET.SubElement(layer, "Option", {"type": "Map"})
        settings = [
            ("name", "circle", "QString"),
            ("color", color, "QString"),
            ("outline_color", "#3b2f2f", "QString"),
            ("outline_style", "solid", "QString"),
            ("outline_width", "0.22", "QString"),
            ("outline_width_unit", "MM", "QString"),
            ("size", "2.2", "QString"),
            ("size_unit", "MM", "QString"),
            ("joinstyle", "round", "QString"),
            ("capstyle", "square", "QString"),
            ("offset", "0,0", "QString"),
            ("offset_unit", "MM", "QString"),
        ]
        for name, value, typ in settings:
            ET.SubElement(options, "Option", {"name": name, "type": typ, "value": value})

    ramp = ET.SubElement(
        renderer,
        "colorramp",
        {"type": "gradient", "name": "Yellow to red", "classificationMode": "continuous"},
    )
    ET.SubElement(ramp, "Option", {"name": "color1", "type": "QString", "value": "#ffffb2"})
    ET.SubElement(ramp, "Option", {"name": "color2", "type": "QString", "value": "#bd0026"})
    ET.SubElement(renderer, "classificationMethod", {"id": "GraduatedColor"})
    ET.SubElement(renderer, "rotation", {"field": ""})
    ET.SubElement(renderer, "sizescale", {"field": ""})
    ET.SubElement(root, "layerGeometryType", {"type": "0"})
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = gpd.read_file(INVENTORY)
    if inventory.crs is None:
        fail(f"Inventory has no CRS: {INVENTORY}")
    if "GL_ID" not in inventory.columns:
        fail(f"Inventory GL_ID field missing; fields found: {list(inventory.columns)}")
    if len(inventory) != EXPECTED_LAKES:
        fail(f"Inventory has {len(inventory)} rows, expected {EXPECTED_LAKES}")
    if inventory["GL_ID"].isna().any() or inventory["GL_ID"].astype(str).str.strip().eq("").any():
        fail("Inventory has missing/blank GL_ID values")
    if inventory["GL_ID"].duplicated().any():
        fail("Inventory has duplicate GL_ID values")

    # A representative point is computed in the requested projected CRS.
    points = inventory[["GL_ID", "geometry"]].copy().to_crs("EPSG:32645")
    points["geometry"] = points.geometry.representative_point()
    points = points.to_crs("EPSG:4326")

    sources = {
        "lstm_anomaly": ROOT / "data" / "processed" / "lstm_leakage_safe_lake_anomaly_summary.csv",
        "seasonal_anomaly": ROOT / "data" / "processed" / "seasonal_baseline_lake_anomaly_summary.csv",
    }
    inventory_ids = set(inventory["GL_ID"].astype(str))
    for stem, csv_path in sources.items():
        scores = pd.read_csv(csv_path, dtype={"GL_ID": "string"})
        required = ["GL_ID", *FIELDS.keys()]
        missing_columns = [col for col in required if col not in scores.columns]
        if missing_columns:
            fail(f"{csv_path.name} missing columns: {missing_columns}; found {list(scores.columns)}")
        if len(scores) != EXPECTED_LAKES:
            fail(f"{csv_path.name} has {len(scores)} rows, expected {EXPECTED_LAKES}")
        if scores["GL_ID"].isna().any() or scores["GL_ID"].str.strip().eq("").any():
            fail(f"{csv_path.name} has missing/blank GL_ID values")
        if scores["GL_ID"].duplicated().any():
            fail(f"{csv_path.name} has duplicate GL_ID values")
        score_ids = set(scores["GL_ID"].astype(str))
        if score_ids != inventory_ids:
            fail(
                f"{csv_path.name} GL_ID mismatch: {len(inventory_ids-score_ids)} inventory-only, "
                f"{len(score_ids-inventory_ids)} score-only"
            )

        for source_col in FIELDS:
            scores[source_col] = pd.to_numeric(scores[source_col], errors="coerce")
            if scores[source_col].isna().any():
                fail(f"{csv_path.name} has missing/non-numeric values in {source_col}")
        merged = points.merge(scores[required], on="GL_ID", how="left", validate="one_to_one")
        if len(merged) != EXPECTED_LAKES:
            fail(f"{stem} join produced {len(merged)} rows, expected {EXPECTED_LAKES}")
        merged = merged.rename(columns=FIELDS)[["GL_ID", "mean_pct", "p95_pct", "high_mon", "geometry"]]
        if merged[["GL_ID", "mean_pct", "p95_pct", "high_mon"]].isna().any().any():
            fail(f"{stem} has missing required output values before export")
        if not merged.geom_type.eq("Point").all():
            fail(f"{stem} contains non-point geometries")

        shp_path = OUT / f"{stem}.shp"
        merged.to_file(shp_path, driver="ESRI Shapefile", encoding="UTF-8", index=False)
        qml_path = OUT / f"{stem}.qml"
        make_qml(qml_path)

        check = gpd.read_file(shp_path)
        if len(check) != EXPECTED_LAKES:
            fail(f"{shp_path.name} reopens with {len(check)} rows, expected {EXPECTED_LAKES}")
        expected_fields = {"GL_ID", "mean_pct", "p95_pct", "high_mon"}
        if not expected_fields.issubset(check.columns):
            fail(f"{shp_path.name} missing fields after write: {expected_fields-set(check.columns)}")
        if check[list(expected_fields)].isna().any().any():
            fail(f"{shp_path.name} has missing required values after write")
        if check["GL_ID"].astype(str).str.strip().eq("").any():
            fail(f"{shp_path.name} has a blank GL_ID after write")
        if check.geometry.isna().any() or not check.geom_type.eq("Point").all():
            fail(f"{shp_path.name} has missing or non-point geometries")
        if check.crs is None or check.crs.to_epsg() != 4326:
            fail(f"{shp_path.name} CRS is {check.crs}, expected EPSG:4326")
        ET.parse(qml_path)
        print(f"PASS {shp_path.name}: {len(check)} points, EPSG:4326, no missing fields; {qml_path.name} valid XML")


if __name__ == "__main__":
    main()
