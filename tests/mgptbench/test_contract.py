"""A model contract states which modality kinds and how many modalities a model accepts."""

import pytest

from data.modalities.kinds import CompositionalTable
from mgptbench.models.contract import ModelContract


def test_contract_rejects_min_below_one():
    with pytest.raises(ValueError, match="min_modalities must be at least 1, got 0"):
        ModelContract(accepts=(CompositionalTable,), min_modalities=0)


def test_contract_rejects_max_below_min():
    with pytest.raises(
        ValueError, match=r"max_modalities \(1\) must not be below min_modalities \(2\)"
    ):
        ModelContract(accepts=(CompositionalTable,), min_modalities=2, max_modalities=1)
