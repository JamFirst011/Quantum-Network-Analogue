"""
quantum_nodes.py
量子网络节点模块：定义基础节点、BSM节点及量子内存
"""

import random
import math
from dataclasses import dataclass, field
from typing import Optional, List, Dict, TYPE_CHECKING
from enum import Enum

if TYPE_CHECKING:
    from congestion_control import NodeReservationManager


# ─────────────────────────── 枚举 & 数据类 ───────────────────────────

class QubitState(Enum):
    EMPTY = "empty"
    STORED = "stored"
    ENTANGLED = "entangled"
    DECOHERED = "decohered"


@dataclass
class Qubit:
    """单个量子比特"""
    qubit_id: int
    state: QubitState = QubitState.EMPTY
    fidelity: float = 1.0          # 量子保真度 [0,1]
    created_at: float = 0.0        # 创建时间（仿真时间）
    entangled_with: Optional[int] = None   # 纠缠对端 qubit_id

    def decohere(self, elapsed: float, t2_time: float):
        """根据 T2 退相干时间衰减保真度"""
        if self.state in (QubitState.STORED, QubitState.ENTANGLED):
            self.fidelity *= math.exp(-elapsed / t2_time)
            if self.fidelity < 0.5:
                self.state = QubitState.DECOHERED


@dataclass
class QuantumMemory:
    """量子内存：存储若干量子比特"""
    capacity: int = 10
    t2_time: float = 0.1
    qubits: Dict[int, Qubit] = field(default_factory=dict)
    _next_id: int = field(default=0, init=False, repr=False)

    # ── 操作 ──────────────────────────────────────────────────
    def store(self, fidelity: float, current_time: float) -> Optional[int]:
        """存入一个量子比特，返回 qubit_id；若内存满返回 None"""
        if len(self.qubits) >= self.capacity:
            return None
        qid = self._next_id
        self._next_id += 1
        self.qubits[qid] = Qubit(
            qubit_id=qid,
            state=QubitState.STORED,
            fidelity=fidelity,
            created_at=current_time,
        )
        return qid

    def retrieve(self, qid: int) -> Optional[Qubit]:
        """取出并移除一个量子比特"""
        return self.qubits.pop(qid, None)

    def mark_entangled(self, qid: int, remote_qid: int):
        if qid in self.qubits:
            self.qubits[qid].state = QubitState.ENTANGLED
            self.qubits[qid].entangled_with = remote_qid

    def tick(self, current_time: float):
        """仿真时钟推进：更新所有量子比特退相干"""
        for qid, qubit in list(self.qubits.items()):
            elapsed = current_time - qubit.created_at
            qubit.decohere(elapsed, self.t2_time)
            if qubit.state == QubitState.DECOHERED:
                self.retrieve(qid)

    @property
    def occupancy(self) -> int:
        return len(self.qubits)

    @property
    def avg_fidelity(self) -> float:
        if not self.qubits:
            return 0.0
        return sum(q.fidelity for q in self.qubits.values()) / len(self.qubits)


# ─────────────────────────── 基础节点 ────────────────────────────────

class NodeType(Enum):
    BASIC = "BasicNode"
    BSM = "BSMNode"


class BasicNode:
    """
    基础量子节点（终端 / 中继）
    - 持有量子内存
    - 维护通量（throughput）统计
    """

    node_type = NodeType.BASIC

    def __init__(
        self,
        node_id: str,
        memory_capacity: int = 10,
        t2_time: float = 0.1,
        gate_fidelity: float = 0.99,
        emission_rate: float = 1.0,   # 每秒尝试产生光子对的次数
    ):
        self.node_id = node_id
        self.memory = QuantumMemory(capacity=memory_capacity, t2_time=t2_time)
        self.gate_fidelity = gate_fidelity
        self.emission_rate = emission_rate

        # 连接的信道列表（由 QuantumNetwork 填充）
        self.links: List["QuantumLink"] = []

        # 两阶段预约管理器（延迟导入避免循环依赖）
        from simulator.congestion_control import NodeReservationManager
        self.reservation_mgr = NodeReservationManager(node_id)

        # 统计指标
        self._entanglements_attempted: int = 0
        self._entanglements_succeeded: int = 0
        self._qubits_sent: int = 0
        self._qubits_received: int = 0

    # ── 统计访问器 ────────────────────────────────────────────
    @property
    def throughput(self) -> float:
        """成功纠缠数 / 总尝试数（归一化通量）"""
        if self._entanglements_attempted == 0:
            return 0.0
        return self._entanglements_succeeded / self._entanglements_attempted

    @property
    def available_slots(self) -> int:
        """当前真正可用的内存槽 = 容量 - 已占用 - 已预约锁定"""
        used = self.memory.occupancy + self.reservation_mgr.reserved_slots
        return max(0, self.memory.capacity - used)

    @property
    def metrics(self) -> dict:
        m = {
            "node_id": self.node_id,
            "type": self.node_type.value,
            "memory_capacity": self.memory.capacity,
            "memory_occupancy": self.memory.occupancy,
            "reserved_slots": self.reservation_mgr.reserved_slots,
            "available_slots": self.available_slots,
            "avg_fidelity": round(self.memory.avg_fidelity, 4),
            "entanglements_attempted": self._entanglements_attempted,
            "entanglements_succeeded": self._entanglements_succeeded,
            "throughput": round(self.throughput, 4),
            "qubits_sent": self._qubits_sent,
            "qubits_received": self._qubits_received,
        }
        m.update(self.reservation_mgr.metrics)
        return m

    # ── 仿真钩子 ──────────────────────────────────────────────
    def tick(self, current_time: float, dt: float):
        """每个时间步调用：退相干更新"""
        self.memory.tick(current_time)

    def __repr__(self):
        return f"<{self.node_type.value} id={self.node_id}>"


class BSMNode(BasicNode):
    """
    Bell 态测量节点（BSM Node）
    - 负责对两侧到来的光子做联合测量，完成纠缠交换
    - 额外统计 BSM 成功率
    """

    node_type = NodeType.BSM

    def __init__(
        self,
        node_id: str,
        memory_capacity: int = 20,
        t2_time: float = 0.5,
        gate_fidelity: float = 0.95,
        bsm_efficiency: float = 0.85,   # BSM 探测效率
        emission_rate: float = 1.0,
    ):
        super().__init__(node_id, memory_capacity, t2_time, gate_fidelity, emission_rate)
        self.bsm_efficiency = bsm_efficiency
        self._bsm_attempts: int = 0
        self._bsm_successes: int = 0

    def attempt_bsm(self, qubit_a: Qubit, qubit_b: Qubit) -> tuple[bool, float]:
        """
        尝试 Bell 态测量。
        返回 (success, output_fidelity)
        """
        self._bsm_attempts += 1
        if random.random() > self.bsm_efficiency:
            return False, 0.0

        # 输出纠缠保真度 = 两端保真度之积 × 门保真度
        out_fidelity = qubit_a.fidelity * qubit_b.fidelity * self.gate_fidelity
        self._bsm_successes += 1
        return True, out_fidelity

    @property
    def bsm_success_rate(self) -> float:
        if self._bsm_attempts == 0:
            return 0.0
        return self._bsm_successes / self._bsm_attempts

    @property
    def metrics(self) -> dict:
        base = super().metrics
        base.update({
            "bsm_efficiency": self.bsm_efficiency,
            "bsm_attempts": self._bsm_attempts,
            "bsm_successes": self._bsm_successes,
            "bsm_success_rate": round(self.bsm_success_rate, 4),
        })
        return base


# ─────────────────────────── 量子信道 ────────────────────────────────

class QuantumLink:
    """
    两节点间的量子信道
    - 模拟光子传输衰减、传播延迟
    """

    def __init__(
        self,
        link_id: str,
        node_a: BasicNode,
        node_b: BasicNode,
        length_km: float = 10.0,
        attenuation_db_per_km: float = 0.002,   # 标准单模光纤 ~0.2 dB/km
        speed_of_light_km_s: float = 2e5,      # 光纤中光速
    ):
        self.link_id = link_id
        self.node_a = node_a
        self.node_b = node_b
        self.length_km = length_km
        self.attenuation_db_per_km = attenuation_db_per_km
        self.speed_of_light_km_s = speed_of_light_km_s

        # 注册到节点
        node_a.links.append(self)
        node_b.links.append(self)

        # 统计
        self._photons_sent: int = 0
        self._photons_received: int = 0

    @property
    def propagation_delay(self) -> float:
        """单向传播延迟（秒）"""
        return self.length_km / self.speed_of_light_km_s

    @property
    def transmission_probability(self) -> float:
        """光子经过信道后存活的概率（基于衰减）"""
        total_db = self.attenuation_db_per_km * self.length_km
        return 10 ** (-total_db / 10)

    def transmit_photon(self, fidelity: float, attenuation_override: Optional[float] = None) -> tuple[bool, float]:
        """
        尝试发送一个光子。
        attenuation_override: 可在运行时覆盖衰减系数（dB/km）
        返回 (arrived, fidelity_at_receiver)
        """
        self._photons_sent += 1
        db_per_km = attenuation_override if attenuation_override is not None else self.attenuation_db_per_km
        total_db = db_per_km * self.length_km
        prob = 10 ** (-total_db / 10)

        if random.random() < prob:
            self._photons_received += 1
            # 传输过程中保真度轻微损失（建模信道噪声）
            channel_noise = random.gauss(0.99, 0.005)
            channel_noise = max(0.0, min(1.0, channel_noise))
            return True, fidelity * channel_noise
        return False, 0.0

    @property
    def metrics(self) -> dict:
        return {
            "link_id": self.link_id,
            "node_a": self.node_a.node_id,
            "node_b": self.node_b.node_id,
            "length_km": self.length_km,
            "attenuation_db_per_km": self.attenuation_db_per_km,
            "propagation_delay_ms": round(self.propagation_delay * 1000, 4),
            "transmission_prob": round(self.transmission_probability, 4),
            "photons_sent": self._photons_sent,
            "photons_received": self._photons_received,
        }

    def __repr__(self):
        return f"<QuantumLink {self.link_id}: {self.node_a.node_id} <-> {self.node_b.node_id}, {self.length_km} km>"
