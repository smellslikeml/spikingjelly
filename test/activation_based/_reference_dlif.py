"""Reference DLIFNode used only for testing the zoo port.

Transcribed from `Ruichen0424/DSN` (``Network/DNeuro.py``, ``DLIFNode``), the
reference implementation of "The Dormant Spiking Neuron: A State-Driven
Mechanism for Efficient Spiking Neural Networks" (arXiv:2610.21748). The
original file drives the legacy ``spikingjelly.activation_based.neuron`` API;
this transcription keeps its exact dynamics in plain PyTorch so the test does
not depend on the zoo code under test. The dormancy recurrence below follows
the reference file and the paper's dormancy-state section:
dormancy update (with the pre-charge voltage) -> charge -> fire -> reset.
"""

import torch


class ReferenceDLIFNode(torch.nn.Module):
    def __init__(
        self,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        decay_input: bool = True,
        D_threshold: float = -1.0,
        v_reset: float = 0.0,
        surrogate_function=None,
        v_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.tau = tau
        self.v_threshold = v_threshold
        self.decay_input = decay_input
        self.D_threshold = D_threshold
        self.v_reset = v_reset
        self.surrogate_function = surrogate_function
        self.v = v_init
        self.D = 1.0

    def neuronal_charge(self, x: torch.Tensor) -> None:
        if self.decay_input:
            self.v = self.v + (x - self.v) / self.tau
        else:
            self.v = self.v * (1.0 - 1.0 / self.tau) + x

    def neuronal_fire(self) -> torch.Tensor:
        return self.surrogate_function(self.v - self.v_threshold) * self.D

    def neuronal_reset(self, spike: torch.Tensor) -> None:
        if self.v_reset is None:
            self.v = self.v - spike * self.v_threshold
        else:
            self.v = spike * self.v_reset + (1.0 - spike) * self.v

    def single_step_forward(self, x: torch.Tensor) -> torch.Tensor:
        # Broadcast-lazy init of v and D (mirrors the reference's
        # v_float_to_tensor / D_float_to_tensor, without ``.data``).
        if not isinstance(self.v, torch.Tensor):
            self.v = torch.full_like(x, self.v)
        if not isinstance(self.D, torch.Tensor):
            self.D = torch.full_like(x, self.D)
        self.D = self.D * self.surrogate_function(self.v - self.D_threshold)
        self.neuronal_charge(x)
        spike = self.neuronal_fire()
        self.neuronal_reset(spike)
        return spike

    def forward(
        self, x_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spikes = []
        voltages = []
        dormancies = []
        for x in x_seq:
            spikes.append(self.single_step_forward(x))
            voltages.append(self.v)
            dormancies.append(self.D)
        return torch.stack(spikes), torch.stack(voltages), torch.stack(dormancies)
