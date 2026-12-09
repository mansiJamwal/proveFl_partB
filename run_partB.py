"""Part B - federated training on real MNIST with private, verifiable Trimmed Mean.

Every round:
  * each client trains locally on its own MNIST shard and gets an update delta
  * the update goes through the full protocol of the slides (Trimmed Mean branch):
      1. client registration      encrypt chunks + DLP commitments (consistency LogProof: to be added later)
      2. server preprocessing     masks: encrypt, commit (mask consistency proof: to be added later)
      3. online computation       C = EvalSub(c_i, c_j) + sum_k E_beta_k
      4. aggregate verification   (a) recompute C from the public board, refuse to decrypt if it differs
                                  (b) decrypt the masked y, check g^Y == prod X * B
      5. individual verification  ciphertext equality per server (only if 4 fails)
      6. robust selection         MPC: unmask, compare, trim  (MP-SPDZ MASCOT, dishonest majority)
      7. aggregation              sum_i s_i * Enc(u_i); only the aggregate is decrypted
  * the server adds the trimmed mean to the global model, which is tested on the MNIST test set

Examples:
  python run_partB.py --mp-spdz ~/MP-SPDZ                       # 10 clients, 3 rounds, full 784-pixel model
  python run_partB.py --mp-spdz ~/MP-SPDZ --byzantine 2         # 2 poisoning clients; compare with FedAvg
  python run_partB.py --mp-spdz ~/MP-SPDZ --pool 2              # 14x14 images: 4x fewer coordinates, faster
  python run_partB.py --mp-spdz ~/MP-SPDZ --malicious-server 3  # server 3 cheats -> identified, round aborted
  python run_partB.py --mp-spdz ~/MP-SPDZ --unmask-server 4     # server 4 drops all masks -> servers refuse to decrypt
  python run_partB.py --mpc mpyc                                # quick test without MP-SPDZ (honest majority!)

Every run prints a cost table per round and overall, split into setup (once),
preprocessing/offline and online, with time and communication per stage, and
writes it to runtime/benchmark.json (change with --bench-out).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from provefl_tm import bench

from provefl_tm.data import partition, quantize
from provefl_tm.mnist import SoftmaxRegression, load_mnist, split_iid
from provefl_tm.params import Params
from provefl_tm.protocol import TrimmedMeanProtocol, log, make_pairs
from provefl_tm.reference import reference_trimmed_mean

HERE = Path(__file__).resolve().parent


def run_mpc(args, n, f, pos_pairs, y, betas, cost):
    """Runs phase 6 and books its cost. Returns (s, signs)."""
    t0 = time.perf_counter()
    if args.mpc == "mp-spdz":
        from provefl_tm.mpc_mpspdz import run_selection
        s, signs, st = run_selection(args.mp_spdz, n, f, pos_pairs, y, betas, args.reveal_signs, log=log,
                                     protocol=args.mpc_protocol, edabits=args.edabits)
        wall = time.perf_counter() - t0
        name = f"6 MPC {args.mpc_protocol}{' -Y' if args.edabits else ''}"
        if "offline_seconds" in st:
            glob = st.get("global_data_mb", 0.0)
            p0 = st["offline_mb_party0"] + st["online_mb_party0"]
            share = st["offline_mb_party0"] / p0 if p0 else 0.0
            cost.add_time("offline", name + ": preprocessing (triples, bits)", st["offline_seconds"])
            cost.add_bytes("offline", name + ": preprocessing (triples, bits)", glob * share * 1e6,
                           f"party 0: {st['offline_mb_party0']:.1f} MB, {st['offline_rounds']} rounds")
            cost.add_time("online", name + ": online (unmask, compare, trim)", st["online_seconds"])
            cost.add_bytes("online", name + ": online (unmask, compare, trim)", glob * (1 - share) * 1e6,
                           f"party 0: {st['online_mb_party0']:.1f} MB, {st['online_rounds']} rounds")
            other = wall - st["offline_seconds"] - st["online_seconds"]
            cost.add_time("online", name + ": compile/startup/input files (not protocol)", max(other, 0.0))
        else:
            cost.add_time("online", name + ": total (no offline/online split found)", wall)
            cost.add_bytes("online", name + ": total (no offline/online split found)",
                           st.get("global_data_mb", 0.0) * 1e6, f"see {st['log']}")
            log(f"  (MP-SPDZ did not print an offline/online split; see {st['log']})")
        return s, signs
    from provefl_tm.mpc_mpyc import run_selection
    s, signs = run_selection(HERE / "runtime", n, f, pos_pairs, y, betas, args.reveal_signs, log=log)
    cost.add_time("online", "6 MPC MPyC (test backend, offline+online not separated)",
                  time.perf_counter() - t0)
    return s, signs


def protocol_round(proto, params, u_int, args):
    """Phases 1-7 for one round. Returns (trimmed-mean sums as ints, accepted clients, s)."""
    clients = proto.client_registration(u_int)
    if 2 * params.f >= len(clients):
        sys.exit("not enough accepted clients for this f")
    pairs = make_pairs(clients)
    y, failed, faulty = proto.run_pairs(pairs)
    if failed:
        log(f"Verification failed for {len(failed)} pair(s); blamed server(s) {faulty}")
        if faulty:
            log("ROUND ABORTED before any unmasking (clients are not blamed)")
        else:
            suspects = set(pairs[failed[0]])
            for pi in failed[1:]:
                suspects &= set(pairs[pi])
            log(f"ROUND ABORTED: every server computed correctly, so a client's ciphertext and commitment "
                f"disagree (suspect client(s) {sorted(suspects)}). The LogProof, to be added later, "
                f"will reject such a client at registration instead.")
        if args.no_pre_decryption_check:
            log("(pre-decryption check was OFF: a ciphertext may have been decrypted before the checks ran)")
        sys.exit(2)
    log("  aggregate verification PASSED -> proceed to robust selection")

    pos = {c: a for a, c in enumerate(clients)}
    pos_pairs = [(pos[i], pos[j]) for i, j in pairs]
    log(f"Phase 6: MPC selection ({args.mpc}), {len(pairs)} pairs x {u_int.shape[1]} coords")
    s, signs = run_mpc(args, len(clients), params.f, pos_pairs, y, proto.betas, proto.cost)
    sums = proto.encrypted_trimmed_sum(clients, s)

    if not args.no_validate:     # plaintext reference, for checking only (never used by the protocol)
        u_acc = u_int[clients]
        keep_ref, sums_ref = reference_trimmed_mean(u_acc, params.f)
        ok = np.array_equal(s, keep_ref) and np.array_equal(sums, sums_ref)
        msg = f"  validation vs plaintext reference: selection + sums match = {ok}"
        if signs is not None:
            ref_signs = np.array([(u_acc[a] - u_acc[b] > 0) for a, b in pos_pairs], dtype=np.int64)
            ok_sg = np.array_equal(signs, ref_signs)
            msg += f"; all {signs.size} MPC signs match = {ok_sg}"
            ok = ok and ok_sg
        log(msg)
        if not ok:
            raise RuntimeError("protocol output differs from the plaintext reference")
    return sums, clients, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--servers", type=int, default=5)
    ap.add_argument("--f", type=int, default=2, help="trim f smallest and f largest per coordinate")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--pool", type=int, default=1, help="1 = 28x28 (d=7850), 2 = 14x14 (d=1970)")
    ap.add_argument("--byzantine", type=int, default=0,
                    help="first B clients send poisoned updates (-5 x their real update)")
    ap.add_argument("--malicious-client", type=int, default=None,
                    help="client whose ciphertext does not match its commitment (not caught at "
                         "registration until the LogProof is added; the round then aborts at phase 4)")
    ap.add_argument("--malicious-server", type=int, default=None,
                    help="server that publishes a wrong encrypted contribution")
    ap.add_argument("--unmask-server", type=int, default=None,
                    help="server that publishes C^Delta = Enc(u_i - u_j) without any mask, so that "
                         "decrypting it would leak the raw difference (use the last server, K-1)")
    ap.add_argument("--no-pre-decryption-check", action="store_true",
                    help="demo only: skip the check that stops servers from decrypting an unmasked "
                         "ciphertext, to show the leak it prevents")
    ap.add_argument("--mpc", choices=["mp-spdz", "mpyc"], default="mp-spdz")
    ap.add_argument("--mp-spdz", default="~/MP-SPDZ", help="MP-SPDZ folder with mascot-party.x built")
    ap.add_argument("--mpc-protocol", choices=["mascot", "spdz2k"], default="mascot",
                    help="MP-SPDZ protocol; both are malicious-secure with a dishonest majority")
    ap.add_argument("--edabits", action="store_true", help="compile with -Y (edaBits): faster comparisons")
    ap.add_argument("--reveal-signs", action="store_true", help="also open the comparison bits to check them")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--data-dir", default=str(HERE / "data" / "mnist"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fresh-masks", action="store_true",
                    help="draw new masks every round instead of reusing the round-1 masks")
    ap.add_argument("--bench-out", default=str(HERE / "runtime" / "benchmark.json"))
    args = ap.parse_args()

    t_start = time.time()
    params = Params(num_servers=args.servers, f=args.f, seed=args.seed)
    log(f"Loading MNIST from {args.data_dir} (downloads it the first time)")
    Xtr, ytr, Xte, yte = load_mnist(args.data_dir, args.pool)
    shards = split_iid(len(Xtr), args.clients, args.seed)
    model = SoftmaxRegression(Xtr.shape[1], seed=args.seed)
    fedavg = SoftmaxRegression(Xtr.shape[1], seed=args.seed)   # plaintext baseline, reference only
    d = model.dim
    chunks = partition(d, params.num_servers)
    log(f"MNIST: {len(Xtr)} train / {len(Xte)} test images, {args.clients} clients x ~{len(shards[0])} images, "
        f"d={d} parameters, K={params.num_servers} servers, f={params.f}, byzantine={args.byzantine}")
    acc, loss = model.evaluate(Xte, yte)
    log(f"Round 0: test accuracy {acc:.4f}, loss {loss:.4f}")

    proto = TrimmedMeanProtocol(params, chunks, args.malicious_client, args.malicious_server,
                                args.unmask_server, not args.no_pre_decryption_check)
    proto.reuse_masks = not args.fresh_masks
    history, round_costs, overall = [], [], bench.Cost()
    overall.merge(proto.setup_cost)
    for rnd in range(1, args.rounds + 1):
        proto.cost = bench.Cost()
        t0 = time.time()
        log(f"================ Round {rnd}/{args.rounds} ================")
        rng = np.random.default_rng(args.seed + rnd)
        deltas, fa_deltas = [], []
        for c, idx in enumerate(shards):
            dl = model.local_train(Xtr[idx], ytr[idx], args.lr, args.batch_size, args.local_epochs, rng)
            fa = fedavg.local_train(Xtr[idx], ytr[idx], args.lr, args.batch_size, args.local_epochs, rng)
            if c < args.byzantine:            # model-poisoning clients
                dl, fa = -5.0 * dl, -5.0 * fa
            deltas.append(dl)
            fa_deltas.append(fa)
        deltas = np.stack(deltas)
        log(f"  local training done on all clients ({time.time() - t0:.1f}s)")

        u_int = quantize(deltas, params.scale_bits)
        params.check(len(deltas), int(np.abs(u_int).max()))
        sums, clients, s = protocol_round(proto, params, u_int, args)
        tm = sums / (len(clients) - 2 * params.f) / (1 << params.scale_bits)
        model.params = model.params + tm
        fedavg.params = fedavg.params + np.mean(fa_deltas, axis=0)

        acc, loss = model.evaluate(Xte, yte)
        fa_acc, _ = fedavg.evaluate(Xte, yte)
        kept = {i: int(s[r].sum()) for r, i in enumerate(clients)}
        log(f"Round {rnd}: test accuracy {acc:.4f}, loss {loss:.4f}   "
            f"(plain FedAvg reference: {fa_acc:.4f})   round time {time.time() - t0:.0f}s")
        log(f"  coordinates kept per client: {kept}")
        history.append((rnd, acc, loss, fa_acc))
        round_costs.append(proto.cost)
        overall.merge(proto.cost)
        print(proto.cost.table(f"Cost of round {rnd} (client local training and validation not included):"),
              flush=True)

    out = HERE / "runtime"
    out.mkdir(exist_ok=True)
    np.save(out / "global_model.npy", model.params)
    log("Summary (round, accuracy, loss, FedAvg reference accuracy):")
    for h in history:
        log(f"  {h[0]:2d}  {h[1]:.4f}  {h[2]:.4f}  {h[3]:.4f}")
    print(overall.table(f"Overall cost: setup once + {args.rounds} round(s)"), flush=True)
    bench.save(args.bench_out, round_costs, overall, {
        "clients": args.clients, "servers": params.num_servers, "f": params.f, "d": d,
        "pairs": len(clients) * (len(clients) - 1) // 2, "rounds": args.rounds, "mpc": args.mpc,
        "mpc_protocol": args.mpc_protocol, "edabits": args.edabits, "reuse_masks": not args.fresh_masks,
        "ciphertext_bytes": proto.he.ct_bytes, "partial_decryption_bytes": proto.he.partial_bytes,
        "comm_model": "each published/sent object counted once at serialized size; "
                      "MP-SPDZ bytes are its global total split by party 0's offline/online ratio"})
    log(f"Saved {out / 'global_model.npy'} and {args.bench_out}; total time {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
