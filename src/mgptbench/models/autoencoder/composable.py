"""[purbancz] Generic container chaining the autoencoder components - ADR 0006."""

from collections.abc import Callable

from torch import Tensor, nn

from data.modalities.kinds import CompositionalTable
from mgptbench.models.autoencoder.base import AutoEncoder, AutoEncoderOutput
from mgptbench.models.components import Decoder, Encoder, Head, Latent, Tokenizer
from mgptbench.models.contract import ModelContract


class ComposableAutoEncoder(AutoEncoder, nn.Module):
    """[purbancz] Architecture: Tokenizer -> Encoder -> Latent -> Decoder -> Head"""

    # One value per feature, any number of tables
    contract = ModelContract(accepts=(CompositionalTable,))

    def __init__(
        self,
        layout: dict[str, dict],
        tokenizer: Callable[[dict[str, dict]], Tokenizer],
        encoder: Encoder,
        latent: Latent,
        decoder: Decoder,
        head: Head,
    ):
        # [purbancz] tokenizer is a factory, because its size depends on the data layout.
        super().__init__()
        self.layout = layout
        self.tokenizer = tokenizer(layout)
        self.encoder = encoder
        self.latent = latent
        self.decoder = decoder
        self.head = head

    def forward(self, inputs: dict[str, Tensor]) -> AutoEncoderOutput:
        latent = self.encode(inputs)
        return AutoEncoderOutput(latent=latent, reconstructions=self.decode(latent))

    def encode(self, inputs: dict[str, Tensor]) -> Tensor:
        if set(inputs) != set(self.layout):
            raise ValueError(
                f"Expected inputs for modalities {sorted(self.layout)}, got {sorted(inputs)}."
            )
        # Components work on (batch_size, num_features, 1): one value per feature token
        ordered_inputs = {modality: inputs[modality].unsqueeze(-1) for modality in self.layout}

        latent: Tensor = self.latent.to_latent(self.encoder(self.tokenizer(ordered_inputs)))
        return latent

    def decode(self, latent: Tensor) -> dict[str, Tensor]:
        decoded_latent = self.latent.from_latent(latent).unsqueeze(1)
        queries = {
            modality: decoded_latent + self.tokenizer.feature_embeddings(modality)
            for modality in self.layout
        }
        return {
            modality: self.head(hidden_states).squeeze(-1)
            for modality, hidden_states in self.decoder(queries).items()
        }
