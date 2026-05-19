"""
transport_layer.py
量子网络传输层：滑动窗口、自定义拥塞控制策略
"""

import math
from abc import ABC, abstractmethod
from collections import deque
from typing import Callable, Deque, Dict, List, Optional


# ─────────────────────────── 窗口调整策略基类 ────────────────────────

class WindowStrategy(ABC):
    """
    可插拔的传输层窗口调整策略接口。
    子类只需实现 on_success / on_failure / on_tick 三个钩子。
    """

    def __init__(self, initial_window: int = 4, min_window: int = 1, max_window: int = 64):
        self.window = initial_window
        self.min_window = min_window
        self.max_window = max_window

    @abstractmethod
    def on_success(self) -> None:
        """一次成功的纠缠/传输后调用"""

    @abstractmethod
    def on_failure(self) -> None:
        """一次失败（光子丢失 / BSM 失败）后调用"""

    def on_tick(self, current_time: float) -> None:
        """每个时间步调用（可选，默认空实现）"""

    def _clamp(self):
        self.window = max(self.min_window, min(self.max_window, self.window))

    def __repr__(self):
        return f"<{self.__class__.__name__} window={self.window}>"


# ─────────────────────────── 内置策略 ────────────────────────────────

class FixedWindow(WindowStrategy):
    """固定窗口：始终保持初始大小，不做任何调整"""

    def on_success(self): pass
    def on_failure(self): pass


class AdditiveIncreaseMultiplicativeDecrease(WindowStrategy):
    """
    AIMD（TCP 经典策略）
    - 成功：window += 1
    - 失败：window *= 0.5
    """

    def __init__(self, initial_window=4, min_window=1, max_window=64,
                 additive_step: int = 1, multiplicative_factor: float = 0.5):
        super().__init__(initial_window, min_window, max_window)
        self.additive_step = additive_step
        self.multiplicative_factor = multiplicative_factor

    def on_success(self):
        self.window += self.additive_step
        self._clamp()

    def on_failure(self):
        self.window = int(self.window * self.multiplicative_factor)
        self._clamp()


class SlowStart(WindowStrategy):
    """
    慢启动 + 拥塞避免（类 TCP Reno）
    - 慢启动阶段：每次成功 window *= 2
    - 超过阈值后切换为线性增长
    - 失败：ssthresh = window/2, window = 1
    """

    def __init__(self, initial_window=1, min_window=1, max_window=64, ssthresh=16):
        super().__init__(initial_window, min_window, max_window)
        self.ssthresh = ssthresh

    def on_success(self):
        if self.window < self.ssthresh:
            self.window *= 2          # 慢启动
        else:
            self.window += 1          # 拥塞避免
        self._clamp()

    def on_failure(self):
        self.ssthresh = max(1, self.window // 2)
        self.window = self.min_window
        self._clamp()


class FidelityAdaptive(WindowStrategy):
    """
    自定义策略：基于量子保真度的自适应窗口
    - 保真度高 → 扩大窗口（大胆发送更多纠缠请求）
    - 保真度低 → 收缩窗口（避免浪费内存存低质量量子比特）
    """

    def __init__(self, initial_window=4, min_window=1, max_window=32,
                 fidelity_threshold_high: float = 0.9,
                 fidelity_threshold_low: float = 0.7):
        super().__init__(initial_window, min_window, max_window)
        self.fidelity_threshold_high = fidelity_threshold_high
        self.fidelity_threshold_low = fidelity_threshold_low
        self._recent_fidelities: Deque[float] = deque(maxlen=20)

    def record_fidelity(self, fidelity: float):
        self._recent_fidelities.append(fidelity)

    def _avg_fidelity(self) -> float:
        if not self._recent_fidelities:
            return 1.0
        return sum(self._recent_fidelities) / len(self._recent_fidelities)

    def on_success(self):
        avg_f = self._avg_fidelity()
        if avg_f >= self.fidelity_threshold_high:
            self.window += 2
        elif avg_f >= self.fidelity_threshold_low:
            self.window += 1
        else:
            self.window = max(self.min_window, self.window - 1)
        self._clamp()

    def on_failure(self):
        self.window = max(self.min_window, self.window - 1)
        self._clamp()


class CustomStrategy(WindowStrategy):
    """
    完全自定义策略：通过传入回调函数控制窗口行为
    
    用法示例：
        def my_success(strategy):
            strategy.window = min(strategy.window + 3, strategy.max_window)

        def my_failure(strategy):
            strategy.window = strategy.min_window

        strat = CustomStrategy(on_success_fn=my_success, on_failure_fn=my_failure)
    """

    def __init__(
        self,
        initial_window: int = 4,
        min_window: int = 1,
        max_window: int = 64,
        on_success_fn: Optional[Callable[["CustomStrategy"], None]] = None,
        on_failure_fn: Optional[Callable[["CustomStrategy"], None]] = None,
        on_tick_fn: Optional[Callable[["CustomStrategy", float], None]] = None,
    ):
        super().__init__(initial_window, min_window, max_window)
        self._on_success_fn = on_success_fn
        self._on_failure_fn = on_failure_fn
        self._on_tick_fn = on_tick_fn

        # 可供回调读写的用户状态字典
        self.state: Dict = {}

    def on_success(self):
        if self._on_success_fn:
            self._on_success_fn(self)
        self._clamp()

    def on_failure(self):
        if self._on_failure_fn:
            self._on_failure_fn(self)
        self._clamp()

    def on_tick(self, current_time: float):
        if self._on_tick_fn:
            self._on_tick_fn(self, current_time)
        self._clamp()


# ─────────────────────────── 传输层 ──────────────────────────────────

class QuantumTransportLayer:
    """
    量子传输层
    - 维护发送窗口（并发纠缠请求数上限）
    - 追踪 in-flight 请求（未收到确认的纠缠尝试）
    - 通过 WindowStrategy 决定窗口如何调整
    - 记录端到端延迟、吞吐量、丢包率
    """

    def __init__(
        self,
        src_node_id: str,
        dst_node_id: str,
        strategy: Optional[WindowStrategy] = None,
    ):
        self.src_node_id = src_node_id
        self.dst_node_id = dst_node_id
        self.strategy = strategy or AdditiveIncreaseMultiplicativeDecrease()

        # in-flight 请求：{seq_no: send_time}
        self._in_flight: Dict[int, float] = {}
        self._seq_counter: int = 0

        # 统计
        self._total_sent: int = 0
        self._total_acked: int = 0
        self._total_lost: int = 0
        self._total_latency: float = 0.0
        self._total_ce_received: int = 0          # ← 新增：收到 CE 的总次数
        self._window_history: List[tuple] = []   # (time, window_size)

    # ── 窗口查询 ─────────────────────────────────────────────
    @property
    def window(self) -> int:
        return self.strategy.window

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)

    @property
    def can_send(self) -> bool:
        return self.in_flight_count < self.window

    def make_flow_id(self, seq: int) -> str:
        """生成唯一流标识，格式 src→dst#seq"""
        return f"{self.src_node_id}→{self.dst_node_id}#{seq}"

    # ── 发送 / 确认 / 超时 ───────────────────────────────────
    def send(self, current_time: float) -> Optional[int]:
        """尝试发送一个新的纠缠请求，返回序列号；窗口满返回 None"""
        if not self.can_send:
            return None
        seq = self._seq_counter
        self._seq_counter += 1
        self._in_flight[seq] = current_time
        self._total_sent += 1
        return seq

    def ack(self, seq: int, current_time: float, fidelity: float = 1.0) -> float:
        """
        确认一个请求成功。
        返回此次的 RTT（往返时间）。
        """
        send_time = self._in_flight.pop(seq, None)
        if send_time is None:
            return 0.0
        rtt = current_time - send_time
        self._total_acked += 1
        self._total_latency += rtt

        # 通知策略
        if isinstance(self.strategy, FidelityAdaptive):
            self.strategy.record_fidelity(fidelity)
        # self.strategy.on_success()
        return rtt

    def nack(self, seq: int) -> None:
        """标记一个请求失败（光子丢失 / BSM 失败）"""
        self._in_flight.pop(seq, None)
        self._total_lost += 1
        # self.strategy.on_failure()

    def receive_ce(self, count: int = 1) -> None:
        """
        收到 CE（Congestion Experienced）信号。
        触发窗口策略的 on_failure()，模拟 ECN 拥塞响应。
        count : 本轮收到的 CE 次数（可能来自多个中间节点）
        """
        self._total_ce_received += count
        # self.strategy.on_failure()

    def tick(self, current_time: float, timeout: float = 0.1) -> List[int]:
        """
        时间步推进。
        - 超时的 in-flight 请求自动 nack
        - 返回超时的 seq 列表
        """
        self.strategy.on_tick(current_time)
        self._window_history.append((current_time, self.window))

        timed_out = [
            seq for seq, t in self._in_flight.items()
            if current_time - t > timeout
        ]
        for seq in timed_out:
            self.nack(seq)
        return timed_out

    # ── 统计 ─────────────────────────────────────────────────
    @property
    def avg_latency(self) -> float:
        if self._total_acked == 0:
            return 0.0
        return self._total_latency / self._total_acked

    @property
    def loss_rate(self) -> float:
        total = self._total_acked + self._total_lost
        if total == 0:
            return 0.0
        return self._total_lost / total

    @property
    def metrics(self) -> dict:
        return {
            "src": self.src_node_id,
            "dst": self.dst_node_id,
            "strategy": self.strategy.__class__.__name__,
            "window": self.window,
            "total_sent": self._total_sent,
            "total_acked": self._total_acked,
            "total_lost": self._total_lost,
            "total_ce_received": self._total_ce_received,
            "avg_latency_ms": round(self.avg_latency * 1000, 4),
            "loss_rate": round(self.loss_rate, 4),
        }

    @property
    def window_history(self) -> List[tuple]:
        return self._window_history
