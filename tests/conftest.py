import json

import cbor2
import cv2
import numpy as np
import pytest

PASS_NAME = "1791705353_20261011T075553Z_57166"


@pytest.fixture
def omm_file(tmp_path):
    """A GP/OMM seed for the fixture pass, supplied independently of SatDump."""
    record = {
        "OBJECT_NAME": "METEOR-M2 3",
        "OBJECT_ID": "2023-091A",
        "NORAD_CAT_ID": 57166,
        "EPOCH": "2026-10-06T07:45:38.183904",
        "MEAN_MOTION": 14.24053284,
        "ECCENTRICITY": 0.0003277,
        "INCLINATION": 98.59720,
        "RA_OF_ASC_NODE": 325.6356,
        "ARG_OF_PERICENTER": 211.4473,
        "MEAN_ANOMALY": 148.6509,
        "BSTAR": 0.000012472,
        "MEAN_MOTION_DOT": -0.00000014,
        "MEAN_MOTION_DDOT": 0.0,
        "EPHEMERIS_TYPE": 0,
        "CLASSIFICATION_TYPE": "U",
        "ELEMENT_SET_NO": 999,
        "REV_AT_EPOCH": 16941,
    }
    path = tmp_path / "orbit-fixture.json"
    path.write_text(json.dumps(record))
    return path


@pytest.fixture
def decoded_pass(tmp_path):
    """Small synthetic decoded product: useful pixels, known identity, and holes."""
    folder = tmp_path / "archive" / PASS_NAME
    product_dir = folder / "satdump_output" / "MSU-MR"
    product_dir.mkdir(parents=True)
    times = 1791705453.0 + 1.23114 * np.arange(20)
    times[4] = -1
    descriptors = []
    for channel in (2, 4):
        file = f"MSU-MR-{channel}.png"
        cv2.imwrite(str(product_dir / file), np.full((160, 16), 100, dtype=np.uint8))
        descriptors.append(
            {
                "abs_index": channel - 1,
                "file": file,
                "bit_depth": 10,
                "transform": {"type": 2, "ax": 1.0, "ay": 1.0, "bx": -1.6, "by": -1.6},
            }
        )
    product = {
        "product_source": "METEOR M2-3",
        "projection_cfg": {
            "timestamps": times.tolist(),
            "interpolate_timestamps": 8,
            "image_width": 16,
            "timestamp_offset": 1.0,
        },
        "images": descriptors,
    }
    (product_dir / "product.cbor").write_bytes(cbor2.dumps(product))
    (folder / "metadata.json").write_text(json.dumps({"norad_id": 57166, "omm_snapshot_id": 4}))
    (folder / "satdump_output" / "dataset.json").write_text(json.dumps({"satellite": "METEOR-M2-3"}))
    (folder / "satdump_output" / "telemetry.json").write_text(json.dumps([None, {"msu_mr_id": 3}]))
    return folder
