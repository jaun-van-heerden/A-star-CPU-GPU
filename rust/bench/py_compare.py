"""NFR-1: per-configuration collision-check cost of the Python implementation.

Times robot_arm.arm.ArmConfiguration.self_intersect (FK + self-intersection +
obstacles) on random configurations, using the same link lengths and a
comparable obstacle course to rust/lazystar-domains/examples/bench.rs.
Compare with the "ns / vertex check" column printed by:

    cargo run --release --example bench arm

Run from the repository root:  python3 rust/bench/py_compare.py
"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from robot_arm.arm import ArmConfiguration, DEG_STEP  # noqa: E402

ARMS = {
    3: [1.0, 0.8, 0.6],
    5: [0.7, 0.6, 0.5, 0.4, 0.3],
    7: [0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25],
}


def obstacles(reach):
    k = reach / 2.4
    return [
        (complex(1.2 * k, 1.0 * k), 0.3 * k),
        (complex(-1.0 * k, -1.1 * k), 0.25 * k),
        (complex(1.6 * k, -0.2 * k), 0.2 * k),
        (complex(-0.2 * k, 1.6 * k), complex(-1.6 * k, 0.6 * k)),
        (complex(0.6 * k, -1.0 * k), complex(1.8 * k, -0.6 * k)),
    ]


def main(n=20_000):
    random.seed(2026)
    print("| links | Python ns / check |")
    print("|---:|---:|")
    for d, lengths in ARMS.items():
        arm = ArmConfiguration([{"length": l, "angle-limit": 0} for l in lengths], obstacles(sum(lengths)))
        cfgs = [tuple(random.randrange(DEG_STEP) for _ in range(d)) for _ in range(n)]
        t = time.perf_counter()
        for c in cfgs:
            arm.self_intersect(c)
        ns = (time.perf_counter() - t) / n * 1e9
        print(f"| {d} | {ns:,.0f} |")


if __name__ == "__main__":
    main()
