import pytest
import torch

from spikingjelly.activation_based import neuron, surrogate
from _reference_dlif import ReferenceDLIFNode


@pytest.mark.parametrize("decay_input", [True, False])
def test_dormancy_collapses_monotonically_and_never_increases(decay_input):
    torch.manual_seed(3)
    node = neuron.DLIFNode(
        tau=2.0,
        decay_input=decay_input,
        step_mode="m",
        store_v_seq=True,
        store_D_seq=True,
    )
    x_seq = torch.full((8, 4, 5), -2.0)
    node(x_seq)

    # The default surrogate is binary in forward, so D stays at 1.0 while v is
    # above D_threshold and collapses monotonically toward 0 once v drops below.
    assert (node.v_seq < node.D_threshold).any()
    assert (torch.diff(node.D_seq, dim=0) <= 0).all()
    assert torch.equal(node.D_seq[0], torch.ones_like(node.D_seq[0]))
    assert torch.equal(node.D_seq[-1], torch.zeros_like(node.D_seq[-1]))


def test_dormancy_never_increases_with_strong_positive_input():
    torch.manual_seed(5)
    node = neuron.DLIFNode(
        tau=2.0,
        v_reset=4.0,
        step_mode="m",
        store_D_seq=True,
    )
    x_seq = 5.0 + torch.randn(6, 3, 4)
    node(x_seq)

    # sigmoid keeps D at exactly 1.0 in float32 once v - D_threshold is large.
    assert torch.equal(node.D_seq, torch.ones_like(node.D_seq))
    assert torch.equal(node.D, torch.ones_like(node.D))


@pytest.mark.parametrize("decay_input", [True, False])
def test_matches_reference_implementation(decay_input):
    torch.manual_seed(2026)
    x_seq = torch.randn(16, 4, 8)
    reference = ReferenceDLIFNode(
        tau=2.0,
        decay_input=decay_input,
        surrogate_function=surrogate.Sigmoid(),
    )
    spikes_ref, v_ref, D_ref = reference(x_seq)

    node = neuron.DLIFNode(tau=2.0, decay_input=decay_input, step_mode="s")
    spikes = []
    voltages = []
    dormancies = []
    for x in x_seq:
        spikes.append(node(x))
        voltages.append(node.v)
        dormancies.append(node.D)

    torch.testing.assert_close(torch.stack(spikes), spikes_ref)
    torch.testing.assert_close(torch.stack(voltages), v_ref)
    torch.testing.assert_close(torch.stack(dormancies), D_ref)


def test_fire_uses_dormancy_updated_before_charge():
    # Step 1 drives v below D_threshold, collapsing D to 0 with the pre-charge
    # voltage. Step 2 depolarizes v past v_threshold, but the fire output at
    # step 2 uses the D updated from step 1's v, so it must stay 0. Computing
    # the dormancy update after charge would emit a full spike instead.
    node = neuron.DLIFNode(tau=2.0, v_reset=None, step_mode="s")
    node(torch.full((2, 3), -10.0))
    # D after step 1 still reflects the pre-step v (= 0), which is above
    # D_threshold; the collapse happens on step 2, before its charge.
    assert torch.equal(node.D, torch.ones_like(node.v))
    spike = node(torch.full((2, 3), 10.0))
    assert torch.equal(node.D, torch.zeros_like(node.v))
    assert torch.equal(spike, torch.zeros_like(spike))
    assert (node.v > node.v_threshold).all()


@pytest.mark.parametrize("decay_input", [True, False])
def test_no_op_equivalence_with_lif_node(decay_input):
    torch.manual_seed(7)
    x_seq = 4.0 + torch.randn(10, 2, 6)
    shared = surrogate.Sigmoid()
    dormant = neuron.DLIFNode(
        tau=2.0,
        decay_input=decay_input,
        v_reset=4.0,
        surrogate_function=shared,
        step_mode="m",
    )
    lif = neuron.LIFNode(
        tau=2.0,
        decay_input=decay_input,
        v_reset=4.0,
        surrogate_function=shared,
        step_mode="m",
    )
    spikes_dormant = dormant(x_seq)
    spikes_lif = lif(x_seq)

    assert torch.equal(spikes_dormant, spikes_lif)
    torch.testing.assert_close(dormant.v, lif.v)
    assert torch.equal(dormant.D, torch.ones_like(dormant.D))


def test_single_and_multi_step_consistency_and_store_D_seq():
    torch.manual_seed(11)
    x_seq = torch.randn(6, 3, 4)

    node_s = neuron.DLIFNode(step_mode="s", store_D_seq=True)
    spikes_s = []
    D_s = []
    for x in x_seq:
        spikes_s.append(node_s(x))
        D_s.append(node_s.D)

    node_m = neuron.DLIFNode(step_mode="m", store_D_seq=True)
    spikes_m = node_m(x_seq)

    torch.testing.assert_close(torch.stack(spikes_s), spikes_m)
    torch.testing.assert_close(torch.stack(D_s), node_m.D_seq)
    assert node_m.D_seq.shape == x_seq.shape
    torch.testing.assert_close(node_s.D, node_m.D)

    node_m.store_D_seq = False
    assert node_m.D_seq is None


def test_reset_semantics_and_gradient_flow():
    torch.manual_seed(13)
    for v_reset in [0.0, 0.5, None]:
        x = torch.randn(6, 2, 3, requires_grad=True)
        node = neuron.DLIFNode(
            tau=2.0,
            v_reset=v_reset,
            step_mode="m",
            store_v_seq=True,
            store_D_seq=True,
        )
        spikes = node(x)
        assert spikes.shape == x.shape
        (spikes.sum() + node.v.sum() + node.D.sum()).backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert node.v_seq is not None and node.D_seq is not None

        node.reset()
        assert node.D == 1.0
        assert node.D_seq is None
        assert node.v_seq is None
        assert node.v == (0.0 if v_reset is None else v_reset)


def test_explicit_state_forward_matches_ordinary_forward():
    torch.manual_seed(17)
    x_seq = torch.randn(5, 2, 4)
    node = neuron.DLIFNode(step_mode="m")
    spikes_managed = node(x_seq)
    v_final, D_final = node.v, node.D

    node.reset()
    spikes_functional, (v_next, D_next) = node.functional_forward(
        (x_seq,), (node.v, node.D)
    )
    torch.testing.assert_close(spikes_functional[0], spikes_managed)
    torch.testing.assert_close(v_next, v_final)
    torch.testing.assert_close(D_next, D_final)
    # The functional path must not touch live memories or monitoring traces.
    assert node.D == 1.0 and node.v == 0.0
    assert node.D_seq is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_broadcasting_shapes_and_dtype_smoke(dtype):
    torch.manual_seed(19)
    x_seq = torch.randn(4, 2, 3, 5, 4, dtype=dtype)
    node = neuron.DLIFNode(
        tau=2.0,
        v_reset=4.0,
        step_mode="m",
        store_D_seq=True,
    )
    spikes = node(x_seq)
    assert spikes.shape == x_seq.shape
    assert spikes.dtype == dtype
    assert node.D_seq.shape == x_seq.shape
    assert node.D_seq.dtype == dtype
    assert node.v.shape == x_seq.shape[1:]
