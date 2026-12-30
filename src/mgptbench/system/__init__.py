"""How models learn: one Lightning system per way of learning, each readable on its own."""

from mgptbench.system.autoencoder import AutoEncoderSystem
from mgptbench.system.fitted_classifier import FittedClassifierSystem
from mgptbench.system.gradient_classifier import GradientClassifierSystem

__all__ = ["AutoEncoderSystem", "FittedClassifierSystem", "GradientClassifierSystem"]
