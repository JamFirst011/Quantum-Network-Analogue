"""
congestion_control.py
两阶段量子内存预约协议 + CE 拥塞通知

协议流程
─────────────────────────────────────────────────────────────
Phase 1  RESERVE
  发送方为路径上每个中间节点（含终点）生成一条
  MemoryReservation，写入该节点的 pending_reservations 列表。
  每条预约携带：流标识 flow_id、请求槽数 slots_needed、
  发起者 requester_id。

Phase 2  COMMIT / CE（在每个时间步的"仲裁"阶段执行）
  每个节点汇总本轮所有 pending_reservations：
    total_slots_requested = Σ slots_needed
    available = capacity - occupancy
    if total_slots_requested > available:
        → 标记本轮 congested = True
        → 对所有请求的 flow_id 发出 CE 通知
    else:
        → 锁定资源（reserved_slots += total）
        → 对所有请求返回 COMMIT

CE 处理
  QuantumNetwork 在每个时间步的 Phase-2 结束后，
  遍历所有传输层：若该 flow 收到 CE，则调用
  transport.receive_ce()，触发窗口策略的 on_failure()。
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Set


# ─────────────────────────── 消息类型 ────────────────────────────────

class ReservationStatus(Enum):
    PENDING  = "PENDING"   # 尚未仲裁
    COMMIT   = "COMMIT"    # 资源已锁定
    CE       = "CE"        # 拥塞，请求被拒绝


@dataclass
class MemoryReservation:
    """
    一条内存预约请求（Phase-1 消息）。
    由发送方在每次尝试发送前生成，写入路径上各中间节点。
    """
    flow_id:      str          # 唯一标识本次通信请求，格式 "src→dst#seq"
    requester_id: str          # 发起预约的节点 id（通常是 src）
    target_node:  str          # 被预约内存的节点 id
    slots_needed: int = 1      # 需要预约的量子内存槽数
    status: ReservationStatus = field(default=ReservationStatus.PENDING, init=False)


# ─────────────────────────── 节点侧仲裁器 ────────────────────────────

class NodeReservationManager:
    """
    挂载在每个节点上，负责：
      1. 收集本时间步到来的所有预约（pending list）
      2. 在仲裁时统计总需求与可用资源，决定 COMMIT 或 CE
      3. 维护已锁定槽数（reserved_slots）——仅在 COMMIT 时增加，
         在实际传输成功/失败后释放
    """

    def __init__(self, node_id: str):
        self.node_id       = node_id
        self.reserved_slots: int = 0          # 当前已预约锁定的槽

        # 本时间步待仲裁的预约列表
        self._pending: List[MemoryReservation] = []

        # 统计
        self._total_reservations_received: int = 0
        self._total_committed:  int = 0
        self._total_ce_issued:  int = 0
        self._congestion_events: List[float] = []   # 发生拥塞的时间戳

    # ── Phase-1 接口 ─────────────────────────────────────────

    def receive_reservation(self, reservation: MemoryReservation):
        """Phase-1：节点收到一条预约请求，加入待仲裁队列"""
        self._pending.append(reservation)
        self._total_reservations_received += 1

    # ── Phase-2 接口 ─────────────────────────────────────────

    def arbitrate(
        self,
        available_slots: int,
        current_time: float,
    ) -> tuple[bool, Set[str]]:
        """
        Phase-2 仲裁：对本时间步所有 pending 请求做集中判断。

        参数
        ────
        available_slots : 当前可用内存槽数（= capacity - occupancy - reserved_slots）
        current_time    : 仿真当前时间（用于记录拥塞时间戳）

        返回
        ────
        (congested, ce_flow_ids)
          congested    : 是否发生拥塞
          ce_flow_ids  : 需要发送 CE 的 flow_id 集合（拥塞时为全部请求方）
        """
        if not self._pending:
            return False, set()

        total_requested = sum(r.slots_needed for r in self._pending)
        congested = total_requested > available_slots

        ce_flow_ids: Set[str] = set()

        if congested:
            # ── CE 路径 ──────────────────────────────────────
            self._congestion_events.append(current_time)
            self._total_ce_issued += len(self._pending)
            for r in self._pending:
                r.status = ReservationStatus.CE
                ce_flow_ids.add(r.flow_id)
        else:
            # ── COMMIT 路径 ──────────────────────────────────
            self.reserved_slots += total_requested
            self._total_committed += len(self._pending)
            for r in self._pending:
                r.status = ReservationStatus.COMMIT

        # 清空本轮队列
        self._pending.clear()
        return congested, ce_flow_ids

    # ── 释放接口（传输完成后调用）────────────────────────────

    def release(self, slots: int = 1):
        """释放已锁定的槽（传输成功或失败后归还）"""
        self.reserved_slots = max(0, self.reserved_slots - slots)

    # ── 统计 ─────────────────────────────────────────────────

    @property
    def metrics(self) -> dict:
        return {
            "node_id":                    self.node_id,
            "reserved_slots":             self.reserved_slots,
            "total_reservations_received":self._total_reservations_received,
            "total_committed":            self._total_committed,
            "total_ce_issued":            self._total_ce_issued,
            "congestion_event_count":     len(self._congestion_events),
            "congestion_times":           self._congestion_events[:],   # 副本
        }


# ─────────────────────────── 全局流追踪器 ────────────────────────────

class CongestionTracker:
    """
    网络级别的 CE 追踪器。
    QuantumNetwork 把每次仲裁产生的 CE flow_id 汇报到这里，
    传输层可查询自己的 flow 是否收到 CE。
    """

    def __init__(self):
        # flow_id → 待处理 CE 次数
        self._ce_pending: Dict[str, int] = {}
        self._total_ce_signals: int = 0

    def signal_ce(self, flow_id: str):
        """记录一次 CE 信号"""
        self._ce_pending[flow_id] = self._ce_pending.get(flow_id, 0) + 1
        self._total_ce_signals += 1

    def pop_ce(self, flow_id: str) -> int:
        """
        取走并清零 flow_id 的 CE 计数，返回本轮 CE 次数。
        传输层在每步 tick 时调用。
        """
        count = self._ce_pending.pop(flow_id, 0)
        return count

    @property
    def total_ce_signals(self) -> int:
        return self._total_ce_signals
