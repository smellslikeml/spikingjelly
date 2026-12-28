from typing import Optional

import torch

from .. import base, functional, surrogate
from .base_node import BaseNode


__all__ = ["DLIFNode"]


class DLIFNode(BaseNode):
    _trace_attributes = (*BaseNode._trace_attributes, "D_seq")

    def __init__(
        self,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        decay_input: bool = True,
        D_threshold: float = -1.0,
        v_reset: Optional[float] = 0.0,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        store_D_seq: bool = False,
        detach_reset: bool = False,
        step_mode: str = "s",
        store_v_seq: bool = False,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <DLIFNode.__init__-cn>` | :ref:`English <DLIFNode.__init__-en>`

        ----

        .. _DLIFNode.__init__-cn:

        * **中文**

        Dormant Spiking Neuron 论文 `The Dormant Spiking Neuron: A State-Driven
        Mechanism for Efficient Spiking Neural Networks
        <https://arxiv.org/abs/2610.21748>`__ 中提出的 Dormant LIF 神经元
        （DLIFNode）。它在标准 LIF 之外为每个神经元维护一个标量休眠状态
        :math:`D`（初始为 ``1.0``），同时缩放发放输出和自身：当膜电位低于
        负的休眠阈值 ``D_threshold`` 时，:math:`D` 单调坍缩到 ``0``，从而关闭
        该神经元的输出，实现实例级的计算削减。

        令 :math:`V[t-1]` 为上一步保存的膜电位，:math:`X[t]` 为当前输入。
        单步动力学按以下顺序执行：

        1. 休眠更新（充电之前），使用上一步的膜电位：

        .. math::
            D[t] = D[t-1] \cdot \sigma\left(V[t-1] - D_{threshold}\right)

        2. 充电（与 :class:`LIFNode` 相同）：

        若 ``decay_input == True``：

        .. math::
            H[t] = V[t-1] + \frac{1}{\tau}(X[t] - (V[t-1] - V_{reset}))

        若 ``decay_input == False``：

        .. math::
            H[t] = V[t-1] - \frac{1}{\tau}(V[t-1] - V_{reset}) + X[t]

        3. 发放，输出乘以休眠状态：

        .. math::
            S[t] = \sigma\left(H[t] - V_{th}\right) \cdot D[t]

        4. 重置（与 :class:`LIFNode` 相同，使用缩放后的 :math:`S[t]`）。

        其中 :math:`\sigma` 为 ``surrogate_function`` 的前向。标准 sigmoid 类
        替代函数的输出位于 :math:`[0, 1]`，因此 :math:`D` 永不增大；只要
        :math:`V[t-1] - D_{threshold}` 足够大（如强去极化输入使膜电位远高于
        ``D_threshold``），替代输出饱和为 ``1``，:math:`D` 保持不变，神经元与
        :class:`LIFNode` 完全等价。

        ``v`` 和 ``D`` 是持久状态，标量初值会在第一次前向时按输入的形状和
        dtype 物化；调用 :meth:`reset` 会把 ``v`` 和 ``D`` 恢复为注册初值。
        ``D_threshold`` 默认为 ``-1.0``，即默认仅在膜电位低于 ``-1.0`` 时加速
        休眠。训练和推理的前向语义相同。

        :param tau: 膜电位时间常数，必须为大于 ``1.0`` 的浮点数
        :type tau: float
        :param v_threshold: 神经元的阈值电压
        :type v_threshold: float
        :param decay_input: 输入是否也会参与衰减
        :type decay_input: bool
        :param D_threshold: 休眠阈值。膜电位低于该值时，休眠状态加速坍缩；
            默认为 ``-1.0``
        :type D_threshold: float
        :param v_reset: 神经元的重置电压。如果不为 ``None``，当神经元释放脉冲后，
            电压会被重置为 ``v_reset``；如果设置为 ``None``，当神经元释放脉冲后，
            电压会被减去 ``v_threshold``
        :type v_reset: Optional[float]
        :param surrogate_function: 替代梯度函数，同时用于休眠更新和发放。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.Sigmoid()``。
            休眠更新的单调性要求该函数的前向输出位于 ``[0, 1]``
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param store_D_seq: 是否保存每个时间步的休眠状态到 ``self.D_seq``。
            多步模式下 ``D_seq`` 的形状为 ``[T, N, *]``；单步模式下每步追加，
            直到调用 ``reset()``。设置为 ``False`` 时不保存，只保留最后时刻的
            ``self.D``。该选项主要用于监控和调试
        :type store_D_seq: bool
        :param detach_reset: 是否将 reset 过程的计算图分离
        :type detach_reset: bool
        :param step_mode: 步进模式，可以为 ``'s'`` (单步) 或 ``'m'`` (多步)
        :type step_mode: str
        :param store_v_seq: 在使用 ``step_mode = 'm'`` 时，是否保存各时间步的电压值
            ``self.v_seq``，行为与 :class:`LIFNode` 相同
        :type store_v_seq: bool
        :raises AssertionError: ``tau`` 不是大于 ``1.0`` 的浮点数，或
            ``D_threshold`` 不是浮点数时抛出

        ----

        .. _DLIFNode.__init__-en:

        * **English**

        The Dormant LIF neuron (DLIFNode) introduced in `The Dormant Spiking
        Neuron: A State-Driven Mechanism for Efficient Spiking Neural Networks
        <https://arxiv.org/abs/2610.21748>`__. On top of a standard LIF it keeps a
        scalar dormancy state :math:`D` per neuron (initialized to ``1.0``) that
        multiplicatively scales both the fire output and itself: whenever the
        membrane potential stays below the negative dormancy threshold
        ``D_threshold``, :math:`D` collapses monotonically toward ``0``, gating the
        neuron off and reducing instance-level compute.

        Let :math:`V[t-1]` be the stored membrane potential of the previous step
        and :math:`X[t]` the current input. The single-step dynamics run in the
        following order:

        1. Dormancy update (before charge), using the previous membrane potential:

        .. math::
            D[t] = D[t-1] \cdot \sigma\left(V[t-1] - D_{threshold}\right)

        2. Charge (identical to :class:`LIFNode`):

        If ``decay_input == True``:

        .. math::
            H[t] = V[t-1] + \frac{1}{\tau}(X[t] - (V[t-1] - V_{reset}))

        If ``decay_input == False``:

        .. math::
            H[t] = V[t-1] - \frac{1}{\tau}(V[t-1] - V_{reset}) + X[t]

        3. Fire, with the output scaled by the dormancy state:

        .. math::
            S[t] = \sigma\left(H[t] - V_{th}\right) \cdot D[t]

        4. Reset (identical to :class:`LIFNode`, using the scaled :math:`S[t]`).

        Here :math:`\sigma` is the forward of ``surrogate_function``. Standard
        sigmoid-like surrogates output values in :math:`[0, 1]`, so :math:`D` never
        increases; once :math:`V[t-1] - D_{threshold}` is large (for example under
        strong depolarizing input that keeps the membrane potential far above
        ``D_threshold``), the surrogate saturates to ``1``, :math:`D` stays at its
        current value and the neuron behaves exactly like :class:`LIFNode`.

        ``v`` and ``D`` are persistent states; scalar initial values are
        materialized with the input shape and dtype at the first forward, and
        :meth:`reset` restores both to their registered initial values.
        ``D_threshold`` defaults to ``-1.0``, so accelerated dormancy only kicks in
        below ``-1.0`` by default. Training and inference share the same forward
        semantics.

        :param tau: Membrane time constant, which must be a float greater than ``1.0``
        :type tau: float
        :param v_threshold: Threshold voltage of the neuron
        :type v_threshold: float
        :param decay_input: Whether the input will decay
        :type decay_input: bool
        :param D_threshold: Dormancy threshold. The dormancy state collapses faster
            when the membrane potential is below this value; defaults to ``-1.0``
        :type D_threshold: float
        :param v_reset: Reset voltage of the neuron. If not ``None``, the neuron's
            voltage will be set to ``v_reset`` after firing a spike. If ``None``,
            the neuron's voltage will subtract ``v_threshold`` after firing a spike
        :type v_reset: Optional[float]
        :param surrogate_function: Surrogate gradient function, used for both the
            dormancy update and the fire. By default (``None``), each instance gets
            its own ``surrogate.Sigmoid()``. The monotonicity of the dormancy update
            requires the forward output to lie in ``[0, 1]``
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param store_D_seq: Whether to store the dormancy state of every time step
            in ``self.D_seq``. In multi-step mode ``D_seq`` has shape ``[T, N, *]``;
            in single-step mode it is appended step by step until ``reset()`` is
            called. When ``False``, only the final ``self.D`` is kept. This option
            is meant for monitoring and debugging
        :type store_D_seq: bool
        :param detach_reset: Whether to detach the computation graph of reset in
            backward
        :type detach_reset: bool
        :param step_mode: The step mode, which can be ``'s'`` (single-step) or
            ``'m'`` (multi-step)
        :type step_mode: str
        :param store_v_seq: When using ``step_mode = 'm'``, whether to store the
            voltage at each time step in ``self.v_seq``, behaving like
            :class:`LIFNode`
        :type store_v_seq: bool
        :raises AssertionError: If ``tau`` is not a float greater than ``1.0``, or
            ``D_threshold`` is not a float
        """
        assert isinstance(tau, float) and tau > 1.0
        assert isinstance(D_threshold, float)

        super().__init__(
            v_threshold,
            v_reset,
            surrogate_function,
            detach_reset,
            step_mode=step_mode,
            store_v_seq=store_v_seq,
        )

        self.tau = tau
        self.decay_input = decay_input
        self.D_threshold = D_threshold

        self.register_memory("D", 1.0)

        self.store_D_seq = store_D_seq

    @property
    def store_D_seq(self) -> bool:
        r"""
        **API Language** - :ref:`中文 <DLIFNode.store_D_seq-cn>` | :ref:`English <DLIFNode.store_D_seq-en>`

        ----

        .. _DLIFNode.store_D_seq-cn:

        * **中文**

        :return: 是否在常规前向后保存休眠状态轨迹 ``self.D_seq``。修改该属性会
            清除已保存的 ``D_seq``
        :rtype: bool

        ----

        .. _DLIFNode.store_D_seq-en:

        * **English**

        :return: Whether to store the dormancy trajectory ``self.D_seq`` after a
            regular forward. Assigning this property clears the cached ``D_seq``
        :rtype: bool
        """
        return self._store_D_seq

    @store_D_seq.setter
    def store_D_seq(self, value: bool) -> None:
        self._store_D_seq = value
        self.D_seq = None

    def reset(self) -> None:
        super().reset()
        self.D_seq = None

    def detach(self) -> None:
        super().detach()
        if isinstance(self.D_seq, torch.Tensor):
            self.D_seq = self.D_seq.detach()

    def extra_repr(self) -> str:
        return super().extra_repr() + (
            f", tau={self.tau}, D_threshold={self.D_threshold}"
        )

    def materialize_states(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[object, ...]:
        states = super().materialize_states(inputs, states, step_mode)
        v, D = states
        if not isinstance(D, torch.Tensor):
            D = torch.full_like(v, D, requires_grad=False)
        elif D.ndim == 0:
            D = D.to(dtype=v.dtype, device=v.device).expand_as(v)
        elif D.shape != v.shape:
            raise ValueError(
                f"{type(self).__name__} dormancy state shape {tuple(D.shape)} "
                f"does not match input {tuple(v.shape)}; call reset_net(node) "
                "or supply matching explicit states."
            )
        elif D.dtype != v.dtype or D.device != v.device:
            D = D.to(dtype=v.dtype, device=v.device)
        return v, D

    def _dormant_update(self, v: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
        # Dormancy uses the previous-step membrane potential and never increases,
        # because the surrogate forward output lies in [0, 1].
        return D * self.surrogate_function(v - self.D_threshold)

    def _dlif_step(
        self, x: torch.Tensor, v: torch.Tensor, D: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        D = self._dormant_update(v, D)
        v = functional.lif_charge(x, v, self.tau, self.decay_input, self.v_reset)
        spike = self.surrogate_function(v - self.v_threshold) * D
        v = functional.voltage_reset(
            v, spike, self.v_threshold, self.v_reset, self.detach_reset
        )
        return spike, v, D

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x = inputs[0]
        v, D = states
        spike, v, D = self._dlif_step(x, v, D)
        return (spike,), (v, D)

    def single_step_forward(self, x: torch.Tensor, *args, **kwargs):
        outputs = super().single_step_forward(x, *args, **kwargs)
        if self.store_D_seq and isinstance(self.D, torch.Tensor):
            self._append_D_seq(self.D)
        return outputs

    def _append_D_seq(self, D: torch.Tensor):
        # Append one single-step dormancy value to ``self.D_seq``, restarting the
        # sequence when the shape, device or dtype changes.
        D_step = D.unsqueeze(0)
        D_seq = self.D_seq
        if (
            D_seq is None
            or D_seq.shape[1:] != D_step.shape[1:]
            or D_seq.device != D_step.device
            or D_seq.dtype != D_step.dtype
        ):
            self.D_seq = D_step.clone()
        else:
            self.D_seq = torch.cat((D_seq, D_step))

    def _multi_step(self, inputs, states, store_v_seq, store_D_seq=None, **kwargs):
        # ``store_D_seq`` uses a ``None`` default so that the functional sequence
        # entry point, which does not pass it, leaves ``self.D_seq`` untouched.
        x_seq = inputs[0]
        v, D = states
        spike_steps = []
        v_steps = []
        D_steps = []
        for t in range(x_seq.shape[0]):
            spike, v, D = self._dlif_step(x_seq[t], v, D)
            spike_steps.append(spike)
            v_steps.append(v)
            D_steps.append(D)
        spikes = torch.stack(spike_steps)
        voltage = torch.stack(v_steps)
        if store_D_seq is not None:
            self.D_seq = torch.stack(D_steps) if store_D_seq else None
        if store_v_seq:
            return (spikes,), (v, D), voltage
        return (spikes,), (v, D), None

    def multi_step_forward(self, x_seq: torch.Tensor, *args, **kwargs):
        # Same managed sequence contract as BaseNode.multi_step_forward, extended
        # to record the dormancy trajectory into ``self.D_seq``.
        inputs = (x_seq, *args)
        memories = self._memories
        states = self.materialize_states(inputs, tuple(memories.values()), "m")
        outputs, states, trace = self._multi_step(
            inputs, states, self.store_v_seq, store_D_seq=self.store_D_seq, **kwargs
        )
        if len(states) != len(memories):
            raise ValueError(
                f"{self._get_name()} returned an incorrect number of states."
            )
        base._commit_states(memories, states)
        self.v_seq = trace
        return outputs[0] if len(outputs) == 1 else outputs
