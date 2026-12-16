import pytest

from switchspeak.baseline import BaselineTagger


@pytest.fixture(scope="session")
def baseline():
    return BaselineTagger()
