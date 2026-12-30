import pytest

from mgptbench.system import AutoEncoderSystem


def test_rejects_a_model_that_is_not_an_autoencoder():
    # Given
    model_schema = {"_target_": "torch.nn.Identity", "layout": {}}

    # When / Then
    with pytest.raises(TypeError, match="AutoEncoder subclasses"):
        AutoEncoderSystem(model_schema=model_schema)


def test_rejects_a_model_schema_without_layout():
    # Given: as saved in checkpoints from before ADR 0014
    model_schema = {"_target_": "mgptbench.models.autoencoder.GutFormer", "data_schema": {}}

    # When / Then
    with pytest.raises(ValueError, match="no data layout"):
        AutoEncoderSystem(model_schema=model_schema)
