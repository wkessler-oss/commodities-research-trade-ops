import pytest

from commodity_platform import db
from commodity_platform.config import load_catalog


@pytest.fixture
def catalog():
    return load_catalog()


@pytest.fixture
def conn(catalog):
    connection = db.connect(":memory:")
    db.init(connection, catalog)
    yield connection
    connection.close()


@pytest.fixture
def instruments(catalog):
    return {i.symbol: i for i in catalog.instruments}


@pytest.fixture
def all_series(catalog):
    return {s.series_id: s for s in catalog.series}
