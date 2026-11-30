"""A model contract states which modality kinds and how many modalities a model accepts."""

import pytest

from data.modalities.base import ModalitySpec
from data.modalities.kinds import CompositionalTable, Graph
from data.modalities.specs import PATHWAYS_HUMANN, TAXONOMY_METAPHLAN
from mgptbench.models.autoencoder import GutFormer
from mgptbench.models.contract import ContractError, ModelContract, check_contract
from mgptbench.nmf.nmf_core import NMF


def test_contract_rejects_min_below_one():
    with pytest.raises(ValueError, match="min_modalities must be at least 1, got 0"):
        ModelContract(accepts=(CompositionalTable,), min_modalities=0)


def test_contract_rejects_max_below_min():
    with pytest.raises(
        ValueError, match=r"max_modalities \(1\) must not be below min_modalities \(2\)"
    ):
        ModelContract(accepts=(CompositionalTable,), min_modalities=2, max_modalities=1)


def test_contract_passes_for_matching_modalities():
    contract = ModelContract(accepts=(CompositionalTable,))
    specs = [
        ModalitySpec(name="taxonomy", kind=CompositionalTable(total=1.0), scope="per_sample"),
        ModalitySpec(name="pathways", kind=CompositionalTable(total=1.0), scope="per_sample"),
    ]

    check_contract(contract, specs)


def test_contract_rejects_wrong_kind():
    contract = ModelContract(accepts=(CompositionalTable,))
    specs = [
        ModalitySpec(name="interactions", kind=Graph(directed=False), scope="per_sample"),
    ]

    with pytest.raises(
        ContractError, match="'interactions' is Graph, the model accepts: CompositionalTable"
    ):
        check_contract(contract, specs)


def test_contract_rejects_too_few_modalities():
    contract = ModelContract(accepts=(CompositionalTable,), min_modalities=2)
    specs = [
        ModalitySpec(name="taxonomy", kind=CompositionalTable(total=1.0), scope="per_sample"),
    ]

    with pytest.raises(ContractError, match="model needs at least 2 modalities, got 1"):
        check_contract(contract, specs)


def test_contract_rejects_too_many_modalities():
    contract = ModelContract(accepts=(CompositionalTable,), max_modalities=1)
    specs = [
        ModalitySpec(name="taxonomy", kind=CompositionalTable(total=1.0), scope="per_sample"),
        ModalitySpec(name="pathways", kind=CompositionalTable(total=1.0), scope="per_sample"),
    ]

    with pytest.raises(ContractError, match="model accepts at most 1 modalities, got 2"):
        check_contract(contract, specs)


def test_contract_without_max_accepts_many_modalities():
    contract = ModelContract(accepts=(CompositionalTable,), max_modalities=None)
    specs = [
        ModalitySpec(name="taxonomy", kind=CompositionalTable(total=1.0), scope="per_sample"),
        ModalitySpec(name="pathways", kind=CompositionalTable(total=1.0), scope="per_sample"),
        ModalitySpec(name="genes", kind=CompositionalTable(total=1.0), scope="per_sample"),
        ModalitySpec(name="enzymes", kind=CompositionalTable(total=1.0), scope="per_sample"),
        ModalitySpec(name="metabolites", kind=CompositionalTable(total=1.0), scope="per_sample"),
    ]

    check_contract(contract, specs)


def test_gut_former_contract_accepts_taxonomy_and_pathways():
    check_contract(GutFormer.contract, [TAXONOMY_METAPHLAN, PATHWAYS_HUMANN])


def test_nmf_contract_rejects_two_modalities():
    with pytest.raises(ContractError, match="model accepts at most 1 modalities, got 2"):
        check_contract(NMF.contract, [TAXONOMY_METAPHLAN, PATHWAYS_HUMANN])
