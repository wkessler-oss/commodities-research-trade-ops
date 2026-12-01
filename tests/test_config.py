import pytest

from commodity_platform.config import CATALOG_PATH, load_catalog


def write(tmp_path, old, new):
    path = tmp_path / "catalog.toml"
    text = CATALOG_PATH.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    return path


def test_catalog_loads(catalog):
    assert {"CL", "NG", "USO"} <= {i.symbol for i in catalog.instruments}


@pytest.mark.parametrize(
    "old, new, message",
    [
        ('symbol = "BZ"', 'symbol = "CL"', "duplicate"),
        ('spot_series = "RWTC"', 'spot_series = "NOPE"', "unknown spot_series"),
        ("spot_tolerance = 0.35", "", "together"),
        ('frequency = "weekly"', 'frequency = "hourly"', "unknown frequency"),
    ],
)
def test_bad_catalog_is_rejected(tmp_path, old, new, message):
    with pytest.raises(ValueError, match=message):
        load_catalog(write(tmp_path, old, new))
