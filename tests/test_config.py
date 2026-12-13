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
        ('expiry_rule = "wti"', "", "need an expiry_rule"),
        ('symbol = "USO"', 'symbol = "USO"\nexpiry_rule = "wti"', "need an expiry_rule"),
        ('expiry_rule = "wti"', 'expiry_rule = "cbot"', "unknown expiry_rule"),
        ('series_id = "WCRAUUS2"\narea = "pet"\nfrequency = "weekly"',
         'series_id = "WCRAUUS2"\narea = "pet"\nfrequency = "monthly"', "weekly series only"),
        ('contract_symbol = "CL{code}.NYM"', 'contract_symbol = "CLF27.NYM"', "placeholder"),
        ("curve_months = 13", "curve_months = 2", "at least 3"),
        ('symbol = "USO"', 'symbol = "USO"\ncurve_months = 13', "need a contract_symbol"),
        ('nearby_series = ["RCLC2", "RCLC3"]', 'nearby_series = ["RCLC9"]',
         "unknown nearby_series"),
        ("ended = 2024-04-05", 'ended = "April 2024"', "must be a date"),
    ],
)
def test_bad_catalog_is_rejected(tmp_path, old, new, message):
    with pytest.raises(ValueError, match=message):
        load_catalog(write(tmp_path, old, new))


def test_every_expiry_rule_is_implemented():
    from commodity_platform import rolls
    from commodity_platform.config import EXPIRY_RULES

    assert set(rolls.RULES) == EXPIRY_RULES == set(rolls.UNUSABLE_SESSIONS)
