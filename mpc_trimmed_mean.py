"""Phase 6 - MPC-based robust selection for Trimmed Mean (slide 21), using MPyC.

Every MPC party is one aggregation server. Party k privately inputs its own
mask shares beta_k (runtime/servers/server_k/beta.npy). The masked values
y_ij,l = Delta_ij,l + sum_k beta_ij,k,l are public (runtime/public/masked_y.npy).

Inside MPC:
    Delta_ij,l = y_ij,l - sum_k beta_ij,k,l          (mask removed privately)
    b_ij,l     = [Delta_ij,l > 0]                    (comparison bit)
    rank_i,l   = #{ j : client i ranks above client j }   (ties broken by index)
    s_i,l      = [f <= rank_i,l < n - f]             (keep the middle n - 2f)
Only s (which clients are retained per coordinate) is opened; with
--reveal-signs the comparison bits are opened too, for the pilot check.

Run (normally started by run_partB.py):
    python mpc_trimmed_mean.py -M5 --runtime runtime
"""
import argparse
import json
from pathlib import Path

import numpy as np
from mpyc.runtime import mpc


async def main(runtime: Path):
    pub = json.loads((runtime / "public" / "mpc_public.json").read_text())
    n, f, d = pub["n"], pub["f"], pub["d"]
    pairs = pub["pairs"]
    P = len(pairs)
    y = np.load(runtime / "public" / "masked_y.npy")

    await mpc.start()
    K = len(mpc.parties)
    if K != pub["num_servers"]:
        raise SystemExit(f"run with -M{pub['num_servers']} (one MPC party per server)")
    secint = mpc.SecInt(pub["secint_bits"])

    # each server inputs ONLY its own mask shares; processed in coordinate
    # blocks so memory stays bounded (coordinates are independent).
    me = mpc.pid
    mine_all = np.load(runtime / "servers" / f"server_{me}" / "beta.npy").astype(object)

    # rank = A @ b + c  (public A, c built from the pair list)
    A = np.zeros((n, P), dtype=object)
    c = np.zeros((n, 1), dtype=object)
    for p, (a, bb) in enumerate(pairs):
        A[a, p] += 1
        A[bb, p] -= 1
        c[bb, 0] += 1

    s_all = np.zeros((n, d), dtype=np.int64)
    signs_all = np.zeros((P, d), dtype=np.int64)
    block = pub.get("block", 128)
    for lo in range(0, d, block):
        hi = min(d, lo + block)
        mine = mine_all[:, lo:hi]
        blank = np.zeros_like(mine)
        beta_sum = None
        for k in range(K):
            x = mpc.input(secint.array(mine if k == me else blank), senders=k)
            beta_sum = x if beta_sum is None else beta_sum + x
        delta = secint.array(y[:, lo:hi].astype(object)) - beta_sum   # unmask inside MPC
        b = delta > 0                                                 # comparison bits
        rank = A @ b + c
        s = (rank >= f) * (rank < n - f)
        s_all[:, lo:hi] = np.asarray(await mpc.output(s), dtype=np.int64)
        if pub.get("reveal_signs"):
            signs_all[:, lo:hi] = np.asarray(await mpc.output(b), dtype=np.int64)

    out = {"s": s_all.tolist()}
    if pub.get("reveal_signs"):
        out["signs"] = signs_all.tolist()
    if me == 0:
        (runtime / "public" / "mpc_output.json").write_text(json.dumps(out))
    await mpc.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--runtime", default="runtime")
    args, _ = ap.parse_known_args()            # -M/-I/... are handled by MPyC itself
    mpc.run(main(Path(args.runtime).resolve()))
