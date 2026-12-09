"""Trimmed Mean branch of the extended ProVeFL protocol (slides 12-21).

Roles are simulated in one process, but every value is computed only from
what that role is allowed to see:
  * client i      : its own update u_i
  * server k      : its key share, its own masks beta_k, public ciphertexts
                    and commitments
  * verifier      : public ciphertexts, commitments and decrypted masked values
"""
import secrets
import time
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .bench import Cost
from .dlp import Group, joint_generator
from .threshold_bfv import ThresholdBFV


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class Board:
    """Public bulletin board: everything the servers publish."""
    client_ct: dict = field(default_factory=dict)        # (i, k) -> c_{i,k}
    client_com: dict = field(default_factory=dict)       # i -> [h_{i,l}]
    mask_ct: dict = field(default_factory=dict)          # (srv, pair, chunk) -> E_beta
    mask_com: dict = field(default_factory=dict)         # (srv, pair) -> [B_{ij,k,l}]
    delta_ct: dict = field(default_factory=dict)         # (pair, chunk) -> C^Delta
    contrib_ct: dict = field(default_factory=dict)       # (srv, pair, chunk) -> C^(srv)


class TrimmedMeanProtocol:
    def __init__(self, params, chunks, malicious_client=None, malicious_server=None,
                 unmask_server=None, pre_decryption_check=True):
        self.p = params
        self.K = params.num_servers
        self.chunks = chunks                    # I_1..I_K, chunk k owned by server k
        self.d = sum(len(c) for c in chunks)
        self.malicious_client = malicious_client
        self.malicious_server = malicious_server
        self.unmask_server = unmask_server          # attack: publishes C^Delta without the masks
        self.pre_check = pre_decryption_check       # False only to demonstrate the leak
        self.board = Board()
        self.reuse_masks = True                 # masks generated once, reused in every round
        self._mask_cache = {}                   # (server, (i, j)) -> (beta, B list, [E_beta per chunk])
        self.setup_cost = Cost()
        self.cost = Cost()                      # replaced every round

        log(f"Setup: {self.K}-party threshold BFV key generation (t={params.plaintext_modulus})")
        with self.setup_cost.timer("setup", "0 threshold BFV key generation (K parties)"):
            self.he = ThresholdBFV(self.K, params.plaintext_modulus)
        self.setup_cost.add_bytes("setup", "0 threshold BFV key generation (K parties)",
                                  self.K * self.he.pk_bytes, "each server passes on a public key")
        log(f"  ring dimension {self.he.slots}; joint public key ready")
        with self.setup_cost.timer("setup", "0 joint DLP generator g = g0^(r1...rK)"):
            self.group = Group(joint_generator(self.K))
        self.setup_cost.add_bytes("setup", "0 joint DLP generator g = g0^(r1...rK)", self.K * 256)
        log("  joint DLP generator g = g0^(r_1...r_K) ready")

    # ------------------------------------------------------------------
    # Phase 1 - client registration (slide 12)
    # ------------------------------------------------------------------
    def client_registration(self, u_int):
        n = u_int.shape[0]
        self._u_demo = u_int          # used ONLY to report a leak in the unmask-attack demo
        self.board = Board()          # fresh bulletin board every round
        stage = "1 client: encrypt chunks + DLP commitments"
        log(f"Phase 1: {n} clients encrypt chunks c_(i,k)=Enc(u_(i,I_k)) and commit h_(i,l)=g^u")
        with self.cost.timer("offline", stage):
            for i in range(n):
                self.board.client_com[i] = [self.group.commit(v) for v in u_int[i]]
                for k, idx in enumerate(self.chunks):
                    vals = u_int[i, idx].copy()
                    if i == self.malicious_client and k == 0:
                        vals[0] += 12345          # attack (slide 6): ciphertext of u' != committed u
                    self.board.client_ct[(i, k)] = self.he.encrypt(vals)
        self.cost.add_bytes("offline", stage, n * len(self.chunks) * self.he.ct_bytes + n * self.d * 256,
                            f"{n * len(self.chunks)} ciphertexts + {n * self.d} commitments")
        log("  encryption-commitment consistency proof (LogProof): NOT IMPLEMENTED YET, to be added later;"
            " all clients accepted")
        return list(range(n))

    # ------------------------------------------------------------------
    # Phases 2-5, run block by block over the client pairs so that only a
    # few hundred ciphertexts (~400 KB each) are in memory at a time.
    # In a deployment phase 2 is preprocessing and runs before the round.
    # ------------------------------------------------------------------
    def run_pairs(self, pairs):
        K, d = self.K, self.d
        self.betas = np.zeros((K, len(pairs), d), dtype=np.int64)   # row k is private to server k
        y = np.zeros((len(pairs), d), dtype=np.int64)
        failed, faulty = [], set()
        bs = self.p.pair_block
        log(f"Phases 2-5 over {len(pairs)} pairs in blocks of {bs}:")
        log("  2: servers draw masks beta_(ij,k,l), publish E_beta = Enc(beta) and B = g^beta "
            "(mask consistency proof: to be added later)")
        log("  3: C^Delta = EvalSub(c_i,k, c_j,k);  each server k adds E_beta_k  ->  C = Enc(Delta + beta)")
        if self.pre_check:
            log("  4a: before decrypting, every server recomputes C from the public board and "
                "refuses to decrypt if it differs")
        else:
            log("  4a: pre-decryption check DISABLED (--no-pre-decryption-check, demo only)")
        log("  4b: threshold-decrypt y = Delta + beta, check g^(Y_ij) == prod_l X_(ij,l) * B_(ij,l)")
        log("  5: only for failed pairs, recompute every server's ciphertext and compare")
        for start in range(0, len(pairs), bs):
            block = list(range(start, min(start + bs, len(pairs))))
            self.board = Board(client_ct=self.board.client_ct, client_com=self.board.client_com)
            self.server_preprocessing(pairs, block)
            self.online_computation(pairs, block)
            bad = []
            for pi in block:
                if self.pre_check:
                    with self.cost.timer("online", "4a servers: pre-decryption recompute check"):
                        culprits = self.pre_decryption_check(pairs, pi)
                    if culprits:
                        log(f"  !! pair {pairs[pi]}: C differs from the recomputed chain -> servers REFUSE to "
                            f"decrypt; blamed server(s) {culprits}")
                        bad.append(pi)
                        faulty |= set(culprits)
                        continue
                stage = "4b threshold decryption of masked y"
                with self.cost.timer("online", stage):
                    y[pi] = self.decrypt_masked(pi)
                self.cost.add_bytes("online", stage, len(self.chunks) * self.K * self.he.partial_bytes,
                                    "K partial decryptions per ciphertext")
                self._report_leak(pairs, pi, y[pi])
                with self.cost.timer("online", "4c aggregate DLP check g^Y == prod X*B"):
                    ok = self.first_level_check(pairs, pi, y[pi])
                if not ok:
                    bad.append(pi)
                    with self.cost.timer("online", "5 second-level check (only on failure)"):
                        faulty |= set(self.second_level_verification(pairs, [pi]))
            failed += bad
            log(f"  pairs {block[0]}-{block[-1]} done ({len(block) - len(bad)}/{len(block)} pass aggregate check)")
        return y, failed, sorted(faulty)

    # Phase 2 - server mask generation (slide 13)
    def server_preprocessing(self, pairs, block):
        """Data-independent: runs before the round. Mask consistency proof: to be added later.

        With reuse_masks (default) each server draws its masks for a pair ONCE and
        reuses beta, E_beta and B in every later round; only new pairs cost anything.
        """
        bound = 1 << self.p.mask_bits
        stage = "2 servers: masks beta, E_beta = Enc(beta), B = g^beta"
        new = 0
        with self.cost.timer("offline", stage):
            for k in range(self.K):
                for pi in block:
                    key = (k, tuple(pairs[pi]))
                    if self.reuse_masks and key in self._mask_cache:
                        beta, com, cts = self._mask_cache[key]
                    else:
                        beta = np.array([secrets.randbelow(2 * bound + 1) - bound for _ in range(self.d)],
                                        dtype=np.int64)
                        com = [self.group.commit(b) for b in beta]
                        cts = [self.he.encrypt(beta[idx]) for idx in self.chunks]
                        new += 1
                        if self.reuse_masks:
                            self._mask_cache[key] = (beta, com, cts)
                    self.betas[k, pi] = beta
                    self.board.mask_com[(k, pi)] = com
                    for c, ct in enumerate(cts):
                        self.board.mask_ct[(k, pi, c)] = ct
        self.cost.add_bytes("offline", stage, new * (len(self.chunks) * self.he.ct_bytes + self.d * 256),
                            "published E_beta + B" + (" (generated once, reused in later rounds)"
                                                      if self.reuse_masks else " (fresh every round)"))

    # Phase 3 - online computation (slides 14-15), no proofs needed
    def online_computation(self, pairs, block):
        stage = "3 servers: C^Delta = EvalSub, + E_beta per server"
        with self.cost.timer("online", stage):
            self._online_computation(pairs, block)
        self.cost.add_bytes("online", stage, len(block) * len(self.chunks) * (self.K + 1) * self.he.ct_bytes,
                            "published C^Delta + K contributions")

    def _online_computation(self, pairs, block):
        for pi in block:
            i, j = pairs[pi]
            for c, idx in enumerate(self.chunks):
                # chunk c is held by server c, which computes the difference once
                cur = self.he.sub(self.board.client_ct[(i, c)], self.board.client_ct[(j, c)])
                self.board.delta_ct[(pi, c)] = cur
                for k in range(self.K):
                    if k == self.unmask_server and pi == 0 and c == 0:
                        # attack: publish C^Delta = Enc(u_i - u_j) itself, dropping every mask added so far,
                        # hoping the servers will threshold-decrypt it and reveal the raw difference
                        cur = self.board.delta_ct[(pi, c)]
                    elif k == self.malicious_server and pi == 0 and c == 0:
                        # attack: server publishes a contribution built with a different mask
                        wrong = self.betas[k, pi, idx].copy()
                        wrong[0] += 777
                        cur = self.he.add(cur, self.he.encrypt(wrong))
                    else:
                        cur = self.he.add(cur, self.board.mask_ct[(k, pi, c)])
                    self.board.contrib_ct[(k, pi, c)] = cur

    # Phase 4 - first-level (aggregate) verification (slide 16)
    def decrypt_masked(self, pi):
        """Threshold-decrypt C_ij,l = Enc(Delta + beta) -> y_ij,l (masked, safe to reveal)."""
        row = np.zeros(self.d, dtype=np.int64)
        for c, idx in enumerate(self.chunks):
            row[idx] = self.he.threshold_decrypt(self.board.contrib_ct[(self.K - 1, pi, c)], len(idx))
        return row

    def first_level_check(self, pairs, pi, y_row):
        G = self.group
        i, j = pairs[pi]
        hi, hj = self.board.client_com[i], self.board.client_com[j]
        R = []
        for l in range(self.d):
            X = G.mul(hi[l], G.inv(hj[l]))                                        # X = g^Delta
            B = G.prod(self.board.mask_com[(k, pi)][l] for k in range(self.K))   # B = g^beta
            R.append(G.mul(X, B))                                                 # R = g^(Delta+beta)
        Y = int(y_row.sum())
        return G.commit(Y) == G.prod(R)

    # Phase 4a - pre-decryption check (closes the "decrypt C^Delta directly" attack)
    def pre_decryption_check(self, pairs, pi):
        """Run by EVERY server before it releases its partial decryption share.

        From public data only, recompute C^Delta = EvalSub(c_i, c_j) and then add each
        server's published E_beta in order. The final ciphertext must equal, byte for byte,
        the one the servers are asked to decrypt. Otherwise an honest server refuses, so a
        ciphertext that skips any mask (e.g. C^Delta itself) is never decrypted.
        BFV EvalSub/EvalAdd are deterministic, so honest recomputation matches exactly.
        Returns the blamed servers (empty list = safe to decrypt).
        """
        return self._recompute_chain(pairs, pi, verbose=False)

    def _recompute_chain(self, pairs, pi, verbose):
        i, j = pairs[pi]
        faulty = set()
        for c in range(len(self.chunks)):
            hat = self.he.sub(self.board.client_ct[(i, c)], self.board.client_ct[(j, c)])
            if not self.he.same_ciphertext(hat, self.board.delta_ct[(pi, c)]):
                if verbose:
                    log(f"  !! server {c}: wrong EvalSub for pair {pairs[pi]}, chunk {c}")
                faulty.add(c)          # server c owns chunk c and computed C^Delta
            prev = self.board.delta_ct[(pi, c)]   # judge each server on the input it was given
            for k in range(self.K):
                expected = self.he.add(prev, self.board.mask_ct[(k, pi, c)])
                if not self.he.same_ciphertext(expected, self.board.contrib_ct[(k, pi, c)]):
                    if verbose:
                        log(f"  !! server {k}: inconsistent contribution for pair {pairs[pi]}, chunk {c}")
                    faulty.add(k)
                prev = self.board.contrib_ct[(k, pi, c)]
        return sorted(faulty)

    def _report_leak(self, pairs, pi, y_row):
        """Demo only: say whether the decrypted value is the raw, unmasked difference."""
        if self.unmask_server is None:
            return
        i, j = pairs[pi]
        diff = self._u_demo[i] - self._u_demo[j]
        idx = self.chunks[0]
        if np.array_equal(y_row[idx], diff[idx]):
            log(f"  !! LEAK: pair {pairs[pi]}, chunk 0 decrypted to u_{i} - u_{j} with NO mask "
                f"(first values {diff[idx][:3].tolist()})")

    # Phase 5 - second-level verification (slides 18-19), only on failure
    def second_level_verification(self, pairs, failed):
        faulty = set()
        for pi in failed:
            faulty |= set(self._recompute_chain(pairs, pi, verbose=True))
        return sorted(faulty)

    # ------------------------------------------------------------------
    # Phase 7 - aggregation with the MPC selection bits (slide 21)
    # ------------------------------------------------------------------
    def encrypted_trimmed_sum(self, clients, s):
        """sum_i s_(i,l) * c_(i,l) computed on ciphertexts; only the aggregate is decrypted."""
        log("Phase 7: encrypted aggregation sum_i s_(i,l) * Enc(u_(i,l)); decrypt only the aggregate")
        sums = np.zeros(self.d, dtype=np.int64)
        stage = "7 encrypted aggregation + threshold decryption"
        with self.cost.timer("online", stage):
            for c, idx in enumerate(self.chunks):
                acc = None
                for row, i in enumerate(clients):
                    term = self.he.mul_plain(self.board.client_ct[(i, c)], s[row, idx])
                    acc = term if acc is None else self.he.add(acc, term)
                sums[idx] = self.he.threshold_decrypt(acc, len(idx))
        self.cost.add_bytes("online", stage, len(self.chunks) * self.K * self.he.partial_bytes,
                            "K partial decryptions per chunk")
        return sums


def make_pairs(clients):
    return list(combinations(clients, 2))
