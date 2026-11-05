"""Print every process group this layout builds, and check them against the rank formulas.

Runs on CPU over gloo, so it needs no GPUs — only as many processes as the
layout has ranks::

    torchrun --standalone --nproc-per-node 8 -m tools.check_parallel_groups \
        --tensor-model-parallel-size 2 --expert-model-parallel-size 2

Each rank reports its indices and the members of each of its groups; rank 0
prints them as one table and asserts the invariants the MoE code relies on:

* ``dp == edp * ep + ep_rank`` (expert parallelism is carved out of DP);
* EP and EDP groups hold one TP index each, so the all-to-all and the expert
  gradient reduce never mix TP shards;
* each TP x EP group holds exactly one copy of every expert shard, listed
  ep-major and tp-minor, which is the order the dispatcher reshapes counts in.
"""

from __future__ import annotations

import argparse
import os

import torch.distributed as dist

from model import parallel_state as mpu

_GROUPS = {
    "tp": mpu.get_tensor_model_parallel_group,
    "dp": mpu.get_data_parallel_group,
    "pp": mpu.get_pipeline_model_parallel_group,
    "mp": mpu.get_model_parallel_group,
    "ep": mpu.get_expert_model_parallel_group,
    "edp": mpu.get_expert_data_parallel_group,
    "tp_ep": mpu.get_expert_tensor_and_model_parallel_group,
    "tp_ep_pp": mpu.get_expert_tensor_model_pipeline_parallel_group,
}


def _report() -> dict:
    return {
        "rank": dist.get_rank(),
        "tp": mpu.get_tensor_model_parallel_rank(),
        "dp": mpu.get_data_parallel_rank(),
        "pp": mpu.get_pipeline_model_parallel_rank(),
        "ep": mpu.get_expert_model_parallel_rank(),
        "edp": mpu.get_expert_data_parallel_rank(),
        "groups": {
            name: dist.get_process_group_ranks(get()) for name, get in _GROUPS.items()
        },
    }


def _check(reports: list[dict], tp: int, pp: int, ep: int) -> None:
    by_rank = {r["rank"]: r for r in reports}
    world = len(reports)
    dp = world // (tp * pp)
    edp = dp // ep

    for r in reports:
        assert r["dp"] == r["edp"] * ep + r["ep"], r
        assert r["rank"] == r["pp"] * dp * tp + r["dp"] * tp + r["tp"], r
        g = r["groups"]

        def members_share(name, *keys):
            for m in g[name]:
                for key in keys:
                    assert by_rank[m][key] == r[key], (name, key, r["rank"], m)

        members_share("tp", "pp", "dp")
        members_share("dp", "pp", "tp")
        members_share("pp", "dp", "tp")
        members_share("mp", "dp")
        members_share("ep", "pp", "edp", "tp")
        members_share("edp", "pp", "ep", "tp")
        members_share("tp_ep", "pp", "edp")
        members_share("tp_ep_pp", "edp")

        sizes = {
            "tp": tp, "dp": dp, "pp": pp, "mp": tp * pp,
            "ep": ep, "edp": edp, "tp_ep": tp * ep, "tp_ep_pp": tp * ep * pp,
        }
        for name, size in sizes.items():
            assert len(g[name]) == size, (name, r["rank"], g[name])

        # Gathering over TP x EP must come back as [ep, tp]: group rank i is
        # (ep = i // tp, tp = i % tp).
        for i, m in enumerate(g["tp_ep"]):
            assert (by_rank[m]["ep"], by_rank[m]["tp"]) == (i // tp, i % tp), (r["rank"], g["tp_ep"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-model-parallel-size", type=int, default=1)
    p.add_argument("--pipeline-model-parallel-size", type=int, default=1)
    p.add_argument("--expert-model-parallel-size", type=int, default=1)
    args = p.parse_args()

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(backend="gloo")
    tp = args.tensor_model_parallel_size
    pp = args.pipeline_model_parallel_size
    ep = args.expert_model_parallel_size
    mpu.initialize_model_parallel(tp, pp, expert_model_parallel_size=ep)

    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, _report())

    if dist.get_rank() == 0:
        world = len(reports)
        dp = world // (tp * pp)
        print(f"world={world} tp={tp} pp={pp} dp={dp} ep={ep} edp={dp // ep}\n")
        header = f"{'rank':>4} {'tp':>3} {'dp':>3} {'pp':>3} {'ep':>3} {'edp':>3}  " + "  ".join(
            f"{name:<12}" for name in _GROUPS
        )
        print(header)
        for r in reports:
            groups = "  ".join(f"{str(r['groups'][name]):<12}" for name in _GROUPS)
            print(
                f"{r['rank']:>4} {r['tp']:>3} {r['dp']:>3} {r['pp']:>3} "
                f"{r['ep']:>3} {r['edp']:>3}  {groups}"
            )
        _check(reports, tp, pp, ep)
        print("\n[ok] every group matches the dense and expert rank formulas")

    mpu.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
