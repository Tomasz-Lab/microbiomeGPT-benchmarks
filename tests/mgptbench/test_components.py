"""[purbancz] Unit tests of the reusable component implementations."""

import pytest
import torch
from omegaconf import OmegaConf
from torch import Tensor, nn

from mgptbench.models.autoencoder import ComposableAutoEncoder
from mgptbench.models.components import (
    FeatureEmbeddingTokenizer,
    JointTransformerEncoder,
    LinearHead,
    MeanPooling,
    MLPClassificationHead,
    PooledLinearLatent,
    Pooling,
    SharedTransformerDecoder,
)
from mgptbench.models.components._transformer_stack import TransformerStack

EMBEDDING_DIM = 8
LATENT_SIZE = 4
BATCH_SIZE = 3
STACK = {"num_layers": 1, "num_heads": 2, "dropout": 0.0, "feedforward_dim": 16}


def columns(layout: dict[str, dict]) -> dict[str, list[str]]:
    return {modality: entry["layout"]["columns"] for modality, entry in layout.items()}


class FirstTokenPooling(Pooling):
    def forward(self, hidden_states: Tensor) -> Tensor:
        return hidden_states[:, 0]


class LinearPooling(Pooling):
    """[purbancz] A pooling with its own weights, initialized to ones."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(EMBEDDING_DIM, EMBEDDING_DIM)
        nn.init.ones_(self.projection.weight)
        nn.init.ones_(self.projection.bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        pooled: Tensor = self.projection(hidden_states).mean(dim=1)
        return pooled


@pytest.fixture
def layout() -> dict[str, dict]:
    return {
        "taxonomy": {"kind": "CompositionalTable", "layout": {"columns": ["taxon_0", "taxon_1"]}},
        "pathways": {
            "kind": "CompositionalTable",
            "layout": {"columns": ["pathway_0", "pathway_1", "pathway_2"]},
        },
    }


@pytest.fixture
def inputs(layout) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        modality: torch.rand(BATCH_SIZE, len(names), 1, generator=generator)
        for modality, names in columns(layout).items()
    }


def hidden_states(sequence_length: int) -> Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.rand(BATCH_SIZE, sequence_length, EMBEDDING_DIM, generator=generator)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("num_layers", 0),
        ("num_heads", 0),
        ("feedforward_dim", 0),
        ("dropout", -0.1),
    ],
)
def test_stack_rejects_invalid_settings(setting, value):
    # When / Then
    with pytest.raises(ValueError, match=setting):
        JointTransformerEncoder(EMBEDDING_DIM, stacks=[STACK | {setting: value}])


def test_stack_rejects_unknown_settings():
    # Given: a misspelled key, as it could come from yaml
    stack = {key: value for key, value in STACK.items() if key != "num_heads"} | {"num_head": 2}

    # When / Then
    with pytest.raises(TypeError, match="num_head"):
        SharedTransformerDecoder(EMBEDDING_DIM, stack=stack)


def test_stack_rejects_num_heads_that_do_not_divide_embedding_dim():
    # When / Then
    with pytest.raises(ValueError, match="divisible"):
        JointTransformerEncoder(EMBEDDING_DIM, stacks=[STACK | {"num_heads": 3}])


def test_tokenizer_token_is_value_projection_plus_feature_embedding(layout, inputs):
    # Given
    tokenizer = FeatureEmbeddingTokenizer(layout, EMBEDDING_DIM)

    # When
    tokens = tokenizer(inputs)

    # Then
    for modality, names in columns(layout).items():
        embeddings = tokenizer.feature_embeddings(modality)
        assert embeddings.shape == (len(names), EMBEDDING_DIM)
        expected = tokenizer.value_projection(inputs[modality]) + embeddings
        torch.testing.assert_close(tokens[modality], expected)


def test_encoder_concatenates_modalities_into_one_sequence(layout, inputs):
    # Given
    tokens = FeatureEmbeddingTokenizer(layout, EMBEDDING_DIM)(inputs)
    encoder = JointTransformerEncoder(EMBEDDING_DIM, stacks=[STACK])

    # When
    encoded = encoder(tokens)

    # Then
    assert encoded.shape == (BATCH_SIZE, 2 + 3, EMBEDDING_DIM)


def test_encoder_builds_each_stack_with_its_own_settings():
    # Given: stack settings as Hydra passes them from yaml
    stacks = OmegaConf.create(
        [
            {"num_layers": 2, "num_heads": 2, "dropout": 0.05, "feedforward_dim": 16},
            {"num_layers": 1, "num_heads": 8, "dropout": 0.1, "feedforward_dim": 32},
        ]
    )

    # When
    encoder = JointTransformerEncoder(EMBEDDING_DIM, stacks=stacks)

    # Then
    built = [
        (len(stack.layers), layer.self_attn.num_heads, layer.dropout.p, layer.linear1.out_features)
        for stack in encoder.stacks
        for layer in stack.layers[:1]
    ]
    assert built == [(2, 2, 0.05, 16), (1, 8, 0.1, 32)]


def test_encoder_needs_at_least_one_stack():
    # When / Then
    with pytest.raises(ValueError, match="at least one stack"):
        JointTransformerEncoder(EMBEDDING_DIM, stacks=[])


def test_stack_layers_start_with_their_own_weights():
    # Given
    stack = TransformerStack(EMBEDDING_DIM, **(STACK | {"num_layers": 3}))

    # When
    first, *others = [dict(layer.named_parameters()) for layer in stack.layers]

    # Then: every randomly initialized weight differs between layers
    for name in ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight"):
        assert all(not torch.equal(first[name], other[name]) for other in others), name


def test_stack_runs_its_layers_in_order():
    # Given
    stack = TransformerStack(EMBEDDING_DIM, **(STACK | {"num_layers": 2})).eval()
    states = hidden_states(sequence_length=5)

    # When
    output = stack(states)

    # Then
    torch.testing.assert_close(output, stack.layers[1](stack.layers[0](states)))


def test_mean_pooling_averages_over_the_sequence():
    # Given
    states = hidden_states(sequence_length=5)

    # When
    pooled = MeanPooling()(states)

    # Then
    torch.testing.assert_close(pooled, states.mean(dim=1))


def test_latent_compresses_the_pooled_sequence():
    # Given
    latent = PooledLinearLatent(EMBEDDING_DIM, LATENT_SIZE, pooling=FirstTokenPooling())
    states = hidden_states(sequence_length=5)

    # When
    compressed = latent.to_latent(states)

    # Then
    assert compressed.shape == (BATCH_SIZE, LATENT_SIZE)
    torch.testing.assert_close(compressed, latent.compress(states[:, 0]))


def test_latent_expands_back_to_embedding_dim():
    # Given
    latent = PooledLinearLatent(EMBEDDING_DIM, LATENT_SIZE, pooling=MeanPooling())

    # When
    decoded = latent.from_latent(torch.rand(BATCH_SIZE, LATENT_SIZE))

    # Then
    assert decoded.shape == (BATCH_SIZE, EMBEDDING_DIM)


def test_latent_keeps_the_pooling_initialization():
    # When
    latent = PooledLinearLatent(EMBEDDING_DIM, LATENT_SIZE, pooling=LinearPooling())

    # Then
    projection = latent.pooling.projection
    assert torch.all(projection.weight == 1)
    assert torch.all(projection.bias == 1)


def test_decoder_applies_one_shared_stack_to_each_modality_separately():
    # Given
    decoder = SharedTransformerDecoder(EMBEDDING_DIM, stack=STACK).eval()
    queries = {"taxonomy": hidden_states(2), "pathways": hidden_states(3)}

    # When
    decoded = decoder(queries)

    # Then
    for modality, query in queries.items():
        torch.testing.assert_close(decoded[modality], decoder({modality: query})[modality])
        assert decoded[modality].shape == query.shape


def test_head_projects_each_feature_to_one_value():
    # When
    reconstruction = LinearHead(EMBEDDING_DIM)(hidden_states(sequence_length=5))

    # Then
    assert reconstruction.shape == (BATCH_SIZE, 5, 1)


def test_linear_layers_start_with_zero_bias(layout):
    # Given
    components = [
        FeatureEmbeddingTokenizer(layout, EMBEDDING_DIM),
        JointTransformerEncoder(EMBEDDING_DIM, stacks=[STACK, STACK]),
        PooledLinearLatent(EMBEDDING_DIM, LATENT_SIZE, pooling=MeanPooling()),
        SharedTransformerDecoder(EMBEDDING_DIM, stack=STACK),
        LinearHead(EMBEDDING_DIM),
    ]

    # When
    linear_layers = [
        module
        for component in components
        for module in component.modules()
        if isinstance(module, nn.Linear)
    ]

    # Then
    assert linear_layers
    assert all(torch.all(layer.bias == 0) for layer in linear_layers)


def test_components_compose_into_an_autoencoder(layout, inputs):
    # Given
    model = ComposableAutoEncoder(
        layout=layout,
        tokenizer=lambda layout: FeatureEmbeddingTokenizer(layout, EMBEDDING_DIM),
        encoder=JointTransformerEncoder(EMBEDDING_DIM, stacks=[STACK, STACK]),
        latent=PooledLinearLatent(EMBEDDING_DIM, LATENT_SIZE, pooling=MeanPooling()),
        decoder=SharedTransformerDecoder(EMBEDDING_DIM, stack=STACK),
        head=LinearHead(EMBEDDING_DIM),
    )

    # When
    output = model({modality: values.squeeze(-1) for modality, values in inputs.items()})

    # Then
    for modality, names in columns(layout).items():
        assert output.reconstructions[modality].shape == (BATCH_SIZE, len(names))
    assert output.latent.shape == (BATCH_SIZE, LATENT_SIZE)


@pytest.mark.parametrize("batch_size", [1, BATCH_SIZE])
@pytest.mark.parametrize("hidden_dims", [[], [4], [6, 4]])
@pytest.mark.parametrize(("num_classes", "logits_per_sample"), [(2, ()), (3, (3,))])
def test_classification_head_shape(batch_size, hidden_dims, num_classes, logits_per_sample):
    head = MLPClassificationHead(EMBEDDING_DIM, hidden_dims, num_classes, dropout=0.1)

    logits = head(torch.rand(batch_size, EMBEDDING_DIM))

    assert logits.shape == (batch_size, *logits_per_sample)
