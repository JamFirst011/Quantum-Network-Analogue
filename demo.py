"""
demo.py
量子网络仿真演示（含两阶段预约 & CE 拥塞控制）
运行：python demo.py
"""

from quantum_network import QuantumNetwork
from transport_layer import (
    AdditiveIncreaseMultiplicativeDecrease,
    SlowStart,
    FidelityAdaptive,
    CustomStrategy,
)


def demo_basic_relay():
    print("\n" + "━" * 68)
    print("  Demo 1: Alice → BSM → Bob，无拥塞（内存容量充足）")
    print("━" * 68)

    net = QuantumNetwork(seed=42)
    alice = net.add_node("Alice", memory_capacity=20, t2_time=2.0)
    bsm   = net.add_bsm_node("BSM1", memory_capacity=20, bsm_efficiency=0.9)
    bob   = net.add_node("Bob",   memory_capacity=20, t2_time=2.0)

    net.add_link("a-bsm", alice, bsm, length_km=20.0)
    net.add_link("bsm-b", bsm,   bob, length_km=20.0)
    net.set_transport("Alice", "Bob",
                      strategy=AdditiveIncreaseMultiplicativeDecrease(initial_window=4))

    results = net.run(duration=5.0, dt=0.01)
    net.summary(results)
    return results


def demo_congestion_single_bottleneck():
    print("\n" + "━" * 68)
    print("  Demo 2: BSM 节点内存瓶颈（capacity=2）→ 触发 CE")
    print("━" * 68)

    net = QuantumNetwork(seed=7)
    alice = net.add_node("Alice",    memory_capacity=16, t2_time=2.0)
    bsm   = net.add_bsm_node("BSM1", memory_capacity=2, bsm_efficiency=0.9)
    bob   = net.add_node("Bob",      memory_capacity=16, t2_time=2.0)

    net.add_link("a-bsm", alice, bsm, length_km=15.0)
    net.add_link("bsm-b", bsm,   bob, length_km=15.0)

    net.set_transport("Alice", "Bob",
                      strategy=AdditiveIncreaseMultiplicativeDecrease(
                          initial_window=8, additive_step=2, multiplicative_factor=0.5))

    results = net.run(duration=5.0, dt=0.01, verbose=False)
    net.summary(results)

    ce_events = [e for e in net.event_log if e["type"] == "congestion_ce"]
    print(f"\n  拥塞事件（CE）总计：{len(ce_events)} 次，前 10 条：")
    for e in ce_events[:10]:
        print(f"    t={e['time']:.3f}s  node={e['node']}  flows={e['ce_flows']}")
    return results


def demo_multi_flow_contention():
    print("\n" + "━" * 68)
    print("  Demo 3: Alice→Bob / Carol→Dave 竞争同一 BSM 节点")
    print("━" * 68)

    net = QuantumNetwork(seed=99)
    alice = net.add_node("Alice", memory_capacity=12, t2_time=1.5)
    bob   = net.add_node("Bob",   memory_capacity=12, t2_time=1.5)
    carol = net.add_node("Carol", memory_capacity=12, t2_time=1.5)
    dave  = net.add_node("Dave",  memory_capacity=12, t2_time=1.5)
    bsm   = net.add_bsm_node("BSM_shared", memory_capacity=3, bsm_efficiency=0.88)

    net.add_link("a-bsm", alice, bsm,  length_km=20.0)
    net.add_link("bsm-b", bsm,   bob,  length_km=20.0)
    net.add_link("c-bsm", carol, bsm,  length_km=25.0)
    net.add_link("bsm-d", bsm,   dave, length_km=25.0)

    tr_ab = net.set_transport("Alice", "Bob",
                               strategy=SlowStart(initial_window=1, ssthresh=8))
    tr_cd = net.set_transport("Carol", "Dave",
                               strategy=SlowStart(initial_window=1, ssthresh=8))

    results = net.run(duration=8.0, dt=0.01)
    net.summary(results)
    print(f"\n  Alice→Bob  CE 收到：{tr_ab._total_ce_received} 次")
    print(f"  Carol→Dave CE 收到：{tr_cd._total_ce_received} 次")
    return results


def demo_verbose_ce_protocol():
    print("\n" + "━" * 68)
    print("  Demo 4: verbose — RESERVE / CE / 窗口收缩 全过程（0.1s）")
    print("━" * 68)

    net = QuantumNetwork(seed=5)
    alice = net.add_node("Alice", memory_capacity=10)
    bsm   = net.add_bsm_node("BSM1", memory_capacity=1)   # 极端瓶颈
    bob   = net.add_node("Bob",   memory_capacity=10)

    net.add_link("a-bsm", alice, bsm, length_km=10.0)
    net.add_link("bsm-b", bsm,   bob, length_km=10.0)

    transport = net.set_transport(
        "Alice", "Bob",
        strategy=AdditiveIncreaseMultiplicativeDecrease(initial_window=4))

    results = net.run(duration=0.1, dt=0.01, verbose=True)
    print(f"\n  最终窗口大小：{transport.window}")
    print(f"  CE 收到次数：{transport._total_ce_received}")
    return results


def demo_strategy_comparison_under_congestion():
    print("\n" + "━" * 68)
    print("  Demo 5: 拥塞场景下四种窗口策略的 CE 响应对比")
    print("━" * 68)

    strategies = {
        "AIMD (x0.5)":     AdditiveIncreaseMultiplicativeDecrease(
                               initial_window=8, additive_step=1, multiplicative_factor=0.5),
        "AIMD (x0.75)":    AdditiveIncreaseMultiplicativeDecrease(
                               initial_window=8, additive_step=1, multiplicative_factor=0.75),
        "SlowStart":        SlowStart(initial_window=4, ssthresh=8),
        "FidelityAdaptive": FidelityAdaptive(initial_window=8),
    }

    print(f"\n  {'Strategy':<20s} {'E2E Ent':>8s} {'CE_rcvd':>8s} "
          f"{'Final Win':>10s} {'Loss%':>8s}")
    print("  " + "-" * 60)

    for name, strat in strategies.items():
        net = QuantumNetwork(seed=42)
        alice = net.add_node("Alice", memory_capacity=16)
        bsm   = net.add_bsm_node("BSM1", memory_capacity=3)
        bob   = net.add_node("Bob",   memory_capacity=16)
        net.add_link("a-bsm", alice, bsm, length_km=20.0)
        net.add_link("bsm-b", bsm,   bob, length_km=20.0)
        tr = net.set_transport("Alice", "Bob", strategy=strat)

        res = net.run(duration=5.0, dt=0.01)
        sim = res["simulation"]
        tp  = res["transports"][0]

        print(f"  {name:<20s} {sim['total_e2e_entanglements']:>8d} "
              f"{tp['total_ce_received']:>8d} "
              f"{tp['window']:>10d} "
              f"{tp['loss_rate']*100:>7.1f}%")


if __name__ == "__main__":
    demo_basic_relay()
    demo_congestion_single_bottleneck()
    demo_multi_flow_contention()
    demo_verbose_ce_protocol()
    demo_strategy_comparison_under_congestion()
    print("\n  All demos complete.\n")
