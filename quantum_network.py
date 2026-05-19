"""
quantum_network.py
量子网络构建器 + 仿真引擎（含两阶段内存预约 & CE 拥塞控制）

每个仿真时间步的执行顺序
─────────────────────────────────────────────────────────────
  Step-A  传输层 tick（超时清理，窗口历史记录）
  Step-B  节点内存退相干更新
  Step-C  Phase-1 RESERVE
            所有传输层检查窗口，若可发送则：
              1. 分配序列号 seq，记录到 in-flight
              2. 生成 flow_id = "src→dst#seq"
              3. 沿路径向每个中间节点的 reservation_mgr
                 写入 MemoryReservation
  Step-D  Phase-2 ARBITRATE
            每个节点的 reservation_mgr.arbitrate() 集中判断：
              - 若 total_requested > available_slots → CE
              - 否则 COMMIT，锁定资源
  Step-E  CE 传播
            CongestionTracker 收集所有 CE flow_id；
            传输层调用 receive_ce()，触发窗口收缩
  Step-F  光子传输（仅 COMMIT 的请求才继续）
            成功 → ack + 存入内存 + 释放预约锁
            失败 → nack + 释放预约锁
─────────────────────────────────────────────────────────────
"""

import random
import time
from typing import Dict, List, Optional, Tuple

from simulator.quantum_nodes import BasicNode, BSMNode, QuantumLink, NodeType, Qubit, QubitState
from simulator.transport_layer import QuantumTransportLayer, WindowStrategy, AdditiveIncreaseMultiplicativeDecrease
from simulator.congestion_control import MemoryReservation, CongestionTracker


# ─────────────────────────── 内部请求记录 ────────────────────────────

class _PendingRequest:
    """记录一个已发出预约、等待仲裁结果的请求"""
    __slots__ = ("seq", "flow_id", "path", "transport", "reserved_nodes")

    def __init__(self, seq: int, flow_id: str, path: List[str],
                 transport: QuantumTransportLayer, reserved_nodes: List[str]):
        self.seq            = seq
        self.flow_id        = flow_id
        self.path           = path
        self.transport      = transport
        self.reserved_nodes = reserved_nodes   # 已向哪些节点提交了预约


# ─────────────────────────── 量子网络 ────────────────────────────────

class QuantumNetwork:
    """
    量子网络：持有节点、信道、传输层，驱动仿真循环。
    新增两阶段内存预约协议与 CE 拥塞通知。

    典型用法：
        net = QuantumNetwork()
        alice = net.add_node("Alice", memory_capacity=4)
        bsm   = net.add_bsm_node("BSM1")
        bob   = net.add_node("Bob",   memory_capacity=4)
        net.add_link("a-bsm", alice, bsm, length_km=20)
        net.add_link("bsm-b", bsm,   bob, length_km=20)
        net.set_transport("Alice", "Bob")
        results = net.run(duration=10.0, dt=0.01, attenuation=0.2)
    """

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
        self.nodes:      Dict[str, BasicNode]            = {}
        self.links:      Dict[str, QuantumLink]           = {}
        self.transports: List[QuantumTransportLayer]      = []

        self._ce_tracker = CongestionTracker()

        # 全局仿真统计
        self._sim_time:               float = 0.0
        self._total_e2e_entanglements: int  = 0
        self._total_e2e_fidelity_sum:  float = 0.0
        self._event_log:               List[dict] = []

    # ── 构建 API ─────────────────────────────────────────────

    def add_node(
        self,
        node_id: str,
        memory_capacity: int = 60,
        t2_time: float = 0.2,
        gate_fidelity: float = 0.99,
        emission_rate: float = 1.0,
    ) -> BasicNode:
        node = BasicNode(node_id, memory_capacity, t2_time, gate_fidelity, emission_rate)
        self.nodes[node_id] = node
        return node

    def add_bsm_node(
        self,
        node_id: str,
        memory_capacity: int = 100,
        t2_time: float = 0.05,
        gate_fidelity: float = 0.95,
        bsm_efficiency: float = 0.85,
        emission_rate: float = 1.0,
    ) -> BSMNode:
        node = BSMNode(node_id, memory_capacity, t2_time, gate_fidelity, bsm_efficiency, emission_rate)
        self.nodes[node_id] = node
        return node

    def add_link(
        self,
        link_id: str,
        node_a: BasicNode,
        node_b: BasicNode,
        length_km: float = 5.0,
        attenuation_db_per_km: float = 0.02,
    ) -> QuantumLink:
        link = QuantumLink(link_id, node_a, node_b, length_km, attenuation_db_per_km)
        self.links[link_id] = link
        return link

    def set_transport(
        self,
        src_id: str,
        dst_id: str,
        strategy: Optional[WindowStrategy] = None,
    ) -> QuantumTransportLayer:
        transport = QuantumTransportLayer(src_node_id=src_id, dst_node_id=dst_id, strategy=strategy)
        self.transports.append(transport)
        return transport

    # ── 仿真引擎 ─────────────────────────────────────────────

    def run(
        self,
        duration: float = 10.0,
        dt: float = 0.01,
        attenuation: Optional[float] = None,
        timeout: float = 0.5,
        verbose: bool = False,
    ) -> dict:
        """
        运行仿真（含两阶段预约协议）。

        参数
        ────
        duration    : 仿真总时长（秒）
        dt          : 时间步长（秒）
        attenuation : 覆盖所有信道的衰减系数（dB/km）
        timeout     : 传输层请求超时（秒）
        verbose     : 是否打印每步日志
        """
        self._sim_time = 0.0
        wall_start = time.perf_counter()
        avg_occupancy = []
        step_entaglent = []
        steps = int(duration / dt)

        for step in range(steps):
            cur_entaglement = 0
            t = step * dt
            self._sim_time = t

            # ── Step-A：传输层超时处理 ────────────────────────
            for tr in self.transports:
                timed_out = tr.tick(t, timeout=timeout)
                if verbose and timed_out:
                    print(f"[t={t:.3f}] ⏱  timeout {tr.src_node_id}→{tr.dst_node_id}: {len(timed_out)} req(s)")

            # ── Step-B：退相干更新 ────────────────────────────
            node_num = 0
            cur_occupancy = 0
            for node in self.nodes.values():
                occupancy = node.metrics['memory_occupancy']
                if occupancy != 0:
                    node_num += 1
                    cur_occupancy += occupancy / node.metrics['memory_capacity']
                node.tick(t, dt)
            if node_num != 0:
                avg_occupancy.append(cur_occupancy / node_num)
            else:
                if len(avg_occupancy) == 0:
                    avg_occupancy.append(0)
                else:
                    avg_occupancy.append(avg_occupancy[-1] * 0.8)

            # ── Step-C：Phase-1 RESERVE ───────────────────────
            pending_requests: List[_PendingRequest] = []

            for tr in self.transports:
                while tr.can_send:
                    path = self._find_path(tr.src_node_id, tr.dst_node_id)
                    if path is None or len(path) < 2:
                        break

                    seq     = tr.send(t)
                    if seq is None:
                        break
                    flow_id = tr.make_flow_id(seq)

                    # 向路径上除源节点外的所有节点发送预约
                    # （源节点本身的内存由它自己管理，不走预约）
                    reserved_nodes: List[str] = path[1:]   # 中间节点 + 目的节点
                    for nid in reserved_nodes:
                        node = self.nodes[nid]
                        rsv = MemoryReservation(
                            flow_id=flow_id,
                            requester_id=tr.src_node_id,
                            target_node=nid,
                            slots_needed=1,
                        )
                        node.reservation_mgr.receive_reservation(rsv)

                    pending_requests.append(
                        _PendingRequest(seq, flow_id, path, tr, reserved_nodes)
                    )

                    if verbose:
                        print(f"[t={t:.3f}] 📋 RESERVE  {flow_id}  path={path}")

            # ── Step-D：Phase-2 ARBITRATE ─────────────────────
            # 每个节点集中仲裁本轮所有预约
            ce_flow_ids_global: set = set()
            for nid, node in self.nodes.items():
                congested, ce_ids = node.reservation_mgr.arbitrate(
                    available_slots=node.available_slots,
                    current_time=t,
                )
                if congested:
                    ce_flow_ids_global |= ce_ids
                    self._event_log.append({
                        "time": t,
                        "type": "congestion_ce",
                        "node": nid,
                        "ce_flows": list(ce_ids),
                    })
                    if verbose:
                        print(f"[t={t:.3f}] 🔴 CE  node={nid}  flows={ce_ids}")

            # ── Step-E：CE 传播 ───────────────────────────────
            for flow_id in ce_flow_ids_global:
                self._ce_tracker.signal_ce(flow_id)

            # 每个传输层领取属于自己的 CE 信号
            for tr in self.transports:
                # 找出本传输层在 pending_requests 中哪些被 CE 了
                ce_count_for_tr = 0
                for req in pending_requests:
                    if req.transport is tr and req.flow_id in ce_flow_ids_global:
                        ce_count_for_tr += 1
                        # CE 请求：nack（不传输），释放各节点预约锁
                        tr.nack(req.seq)
                        for nid in req.reserved_nodes:
                            self.nodes[nid].reservation_mgr.release(1)
                if ce_count_for_tr:
                    tr.receive_ce(ce_count_for_tr)

            # ── Step-F：光子传输（仅 COMMIT 的请求）────────────
            for tr in self.transports:
                tr_success = True
                ce = False
                for req in pending_requests:
                    if req.transport is not tr:
                        continue
                    if req.flow_id in ce_flow_ids_global:
                        tr_success = False
                        ce = True
                        continue    # 已在 Step-E 处理
                        

                    src_node = self.nodes[req.transport.src_node_id]
                    dst_node = self.nodes[req.transport.dst_node_id]

                    src_node._entanglements_attempted += 1
                    dst_node._entanglements_attempted += 1

                    success, fidelity = self._route_photon(req.path, attenuation)

                    if success:
                        src_node._entanglements_succeeded += 1
                        dst_node._entanglements_succeeded += 1
                        # self._total_e2e_entanglements += 1
                        cur_entaglement += 1
                        self._total_e2e_fidelity_sum  += fidelity

                        # src_node.memory.store(fidelity, t)
                        dst_node.memory.store(fidelity, t)

                        rtt = req.transport.ack(req.seq, t, fidelity)

                        # 释放沿途预约锁
                        for nid in req.reserved_nodes:
                            self.nodes[nid].reservation_mgr.release(1)

                        self._event_log.append({
                            "time":     t,
                            "type":     "entanglement_success",
                            "flow_id":  req.flow_id,
                            "src":      req.transport.src_node_id,
                            "dst":      req.transport.dst_node_id,
                            "fidelity": round(fidelity, 4),
                            "rtt_ms":   round(rtt * 1000, 4),
                        })
                        if verbose:
                            print(f"[t={t:.3f}] ✅ SUCCESS {req.flow_id}  fidelity={fidelity:.3f}")
                    else:
                        tr_success = False
                        req.transport.nack(req.seq)
                        for nid in req.reserved_nodes:
                            self.nodes[nid].reservation_mgr.release(1)
                        self._event_log.append({
                            "time":    t,
                            "type":    "entanglement_failure",
                            "flow_id": req.flow_id,
                            "src":     req.transport.src_node_id,
                            "dst":     req.transport.dst_node_id,
                        })
                        if verbose:
                            print(f"[t={t:.3f}] ❌ FAIL    {req.flow_id}")
                if not tr_success and ce:
                    tr.strategy.on_failure()
                    if verbose:
                        print(f"[t={t:.3f}] ⬇️  window  {tr.src_node_id}→{tr.dst_node_id} "
                              f"CE×{ce_count_for_tr}  window={tr.window}")
                else:
                    tr.strategy.on_success()
                self._total_e2e_entanglements += cur_entaglement
                step_entaglent.append(cur_entaglement)

        wall_elapsed = time.perf_counter() - wall_start
        return self._collect_metrics(duration, dt, wall_elapsed,avg_occupancy,step_entaglent)

    # ── 光子传输 ─────────────────────────────────────────────

    def _route_photon(
        self,
        path: List[str],
        attenuation: Optional[float],
    ) -> Tuple[bool, float]:
        fidelity = 1.0
        for i in range(len(path) - 1):
            link = self._get_link(path[i], path[i + 1])
            if link is None:
                return False, 0.0
            arrived, fidelity = link.transmit_photon(fidelity, attenuation)
            if not arrived:
                return False, 0.0
            next_node = self.nodes[path[i + 1]]
            if next_node.node_type == NodeType.BSM and i + 1 < len(path) - 1:
                bsm: BSMNode = next_node
                q_in  = Qubit(0, QubitState.STORED, fidelity, 0.0)
                q_out = Qubit(1, QubitState.STORED, fidelity, 0.0)
                ok, fidelity = bsm.attempt_bsm(q_in, q_out)
                if not ok:
                    return False, 0.0
        return True, fidelity

    # ── 路径 & 信道查找 ──────────────────────────────────────

    def _find_path(self, src_id: str, dst_id: str) -> Optional[List[str]]:
        from collections import deque
        visited: set = {src_id}
        queue = deque([[src_id]])
        while queue:
            path = queue.popleft()
            if path[-1] == dst_id:
                return path
            for link in self.nodes[path[-1]].links:
                nb = link.node_b.node_id if link.node_a.node_id == path[-1] else link.node_a.node_id
                if nb not in visited:
                    visited.add(nb)
                    queue.append(path + [nb])
        return None

    def _get_link(self, a: str, b: str) -> Optional[QuantumLink]:
        for link in self.links.values():
            if {link.node_a.node_id, link.node_b.node_id} == {a, b}:
                return link
        return None

    # ── 指标收集 ─────────────────────────────────────────────

    def _collect_metrics(self, duration: float, dt: float, wall_elapsed: float, avg_occupancy: list,step_entaglement:list) -> dict:
        avg_fid = (
            self._total_e2e_fidelity_sum / self._total_e2e_entanglements
            if self._total_e2e_entanglements > 0 else 0.0
        )
        # 汇总各节点拥塞事件总数
        total_ce_events = sum(
            n.reservation_mgr.metrics["congestion_event_count"]
            for n in self.nodes.values()
        )
        return {
            "simulation": {
                "duration_s":                 duration,
                "dt_s":                       dt,
                "wall_time_s":                round(wall_elapsed, 4),
                "total_e2e_entanglements":    self._total_e2e_entanglements,
                "avg_e2e_fidelity":           round(avg_fid, 4),
                "entanglement_rate_per_s":    round(self._total_e2e_entanglements / duration, 4),
                "total_ce_signals":           self._ce_tracker.total_ce_signals,
                "total_node_congestion_events": total_ce_events,
                "average_occupancy_rate": avg_occupancy,
                "step_entaglement": step_entaglement
            },
            "nodes":      [n.metrics for n in self.nodes.values()],
            "links":      [l.metrics for l in self.links.values()],
            "transports": [t.metrics for t in self.transports],
        }

    # ── 摘要打印 ─────────────────────────────────────────────

    @property
    def event_log(self) -> List[dict]:
        return self._event_log

    def summary(self, results: dict):
        sim = results["simulation"]
        print("\n" + "=" * 65)
        print("  QUANTUM NETWORK SIMULATION SUMMARY  (w/ 2-Phase Reservation)")
        print("=" * 65)
        print(f"  Duration             : {sim['duration_s']} s")
        print(f"  Wall time            : {sim['wall_time_s']} s")
        print(f"  E2E Entanglements    : {sim['total_e2e_entanglements']}")
        print(f"  Entanglement Rate    : {sim['entanglement_rate_per_s']} /s")
        print(f"  Avg E2E Fidelity     : {sim['avg_e2e_fidelity']}")
        print(f"  Total CE Signals     : {sim['total_ce_signals']}")
        print(f"  Node Congestion Evts : {sim['total_node_congestion_events']}")
        print(f"  Average Occupancy Rate : {sim['average_occupancy_rate'][:10]}, ...")
        print(f"  Total Average Occupancy Rate : {sum(sim['average_occupancy_rate']) / len(sim['average_occupancy_rate'])}")
        print()
        print("  [ Nodes ]")
        for n in results["nodes"]:
            ce_evts = n.get("congestion_event_count", 0)
            print(f"    {n['node_id']:10s} | type={n['type']:10s} | "
                  f"mem={n['memory_occupancy']}/{n['memory_capacity']} "
                  f"(rsv={n.get('reserved_slots',0)}) | "
                  f"throughput={n['throughput']:.3f} | "
                  f"CE_evts={ce_evts}")
        print()
        print("  [ Links ]")
        for l in results["links"]:
            print(f"    {l['link_id']:12s} | {l['node_a']:8s}<->{l['node_b']:8s} | "
                  f"{l['length_km']} km | atten={l['attenuation_db_per_km']} dB/km | "
                  f"tx_prob={l['transmission_prob']:.3f} | "
                  f"photons={l['photons_received']}/{l['photons_sent']}")
        print()
        print("  [ Transport Layers ]")
        for t in results["transports"]:
            print(f"    {t['src']:8s}→{t['dst']:8s} | "
                  f"strategy={t['strategy']:28s} | "
                  f"window={t['window']:3d} | "
                  f"loss={t['loss_rate']:.3f} | "
                  f"CE_rcvd={t.get('total_ce_received',0):4d} | "
                  f"latency={t['avg_latency_ms']:.2f}ms")
        print("=" * 65)

