# Part B: Private, Verifiable Trimmed Mean on real MNIST (extended ProVeFL)

This repository trains a federated model on the **real MNIST dataset**. Every
round's client updates are aggregated with the **Trimmed Mean branch** of the
slides *Private, Robust and Verifiable Federated Learning* (slides 12–16, 18,
19, 21, summarised on slide 22). The MPC step runs under **MP-SPDZ MASCOT**,
which stays secure with a **dishonest majority**: up to K−1 of the K servers
may be corrupted and actively cheat. The worst they can do is make the round abort.

## What happens in one training round

| # | Slide | Phase | Code |
|---|-------|-------|------|
| – | – | Each client trains softmax regression (784→10, the same model as Part A) on its own MNIST shard and computes its update delta | `provefl_tm/mnist.py` |
| 0 | 5 | Setup (once): K-party threshold BFV keys (OpenFHE multiparty) and the joint generator g = g0^(r1…rK) | `threshold_bfv.py`, `dlp.py` |
| 1 | 12 | Client i sends c_(i,k) = Enc(u_(i,I_k)) to server k and publishes h_(i,l) = g^(u_(i,l)). Consistency proof (LogProof): **to be added later** | `protocol.client_registration` |
| 2 | 13 | **Preprocessing (offline)**: server k draws masks β_(ij,k,l) and publishes E_β and B = g^β. Mask consistency proof: **to be added later** | `protocol.server_preprocessing` |
| 3 | 14–15 | C^Δ = EvalSub(c_(i,k), c_(j,k)), then every server adds its E_β: C = Enc(Δ + Σ_k β_k) | `protocol.online_computation` |
| 4a | 16 | **Pre-decryption check**: before giving its decryption share, every server recomputes C from the public board (EvalSub, then each published E_β in order) and refuses if the ciphertext to decrypt differs byte for byte | `protocol.pre_decryption_check` |
| 4b | 16 | Threshold-decrypt the masked y, then check g^(Y_ij) == Π_l X_(ij,l)·B_(ij,l) | `protocol.first_level_check` |
| 5 | 18–19 | Only if step 4b fails: recompute each server's ciphertexts, compare them, and name the faulty server | `protocol.second_level_verification` |
| 6 | 21 | **MPC (MASCOT)**: Δ = y − Σ_k β_k, b = [Δ>0], rank, s = [f ≤ rank < n−f]. Only s is opened | `mpspdz/trimmed_mean_select.mpc`, `provefl_tm/mpc_mpspdz.py` |
| 7 | 21 | TM = 1/(n−2f)·Σ_i s_i·u_i, computed on ciphertexts. Only this aggregate is decrypted. The global model is updated and tested | `protocol.encrypted_trimmed_sum` |

### Why this holds with a dishonest majority
* **Threshold BFV is K-out-of-K.** Decrypting needs every server's key
  share, so any K−1 colluding servers cannot decrypt a client's update.
* **The mask is the sum of K shares.** Every server adds its own β_k, so
  K−1 colluding servers still cannot remove the honest server's mask from y.
* **The MPC uses MASCOT.** It is SPDZ with OT-based preprocessing and
  information-theoretic MACs: malicious security with abort against K−1 of K
  corrupted parties. Each server's masks are its private MPC input.
  The public masked values y are read by every party from its own copy, and if
  the copies differ, the MAC check fails and the run aborts.
* **No ciphertext is decrypted unless every mask is in it.** A malicious server
  could publish C^Δ = Enc(u_i − u_j) itself (or drop the honest server's E_β)
  and hope the servers decrypt it. Step 4a stops this: each server recomputes
  the whole chain from public data and only releases its decryption share if
  the result matches. Since decryption needs all K shares, one honest server
  refusing is enough. The cost is K+1 ciphertext additions per pair and chunk
  (about 10% extra time for phases 2–5 in a small test).
* **The checks stay public.** The DLP checks (step 4) and the ciphertext
  checks (step 5) use only public data, so any single honest server can run them.

## Repository layout

```
run_partB.py                  main entry: MNIST federated training through the full protocol + cost tables
plot_bench.py                 plots the benchmark sweeps (offline vs online, time and communication)
mpc_trimmed_mean.py           MPyC version of phase 6 (honest-majority, for quick tests only)
mpspdz/trimmed_mean_select.mpc   MP-SPDZ program for phase 6 (MASCOT, dishonest majority)
provefl_tm/
  protocol.py                 phases 1-7 (client registration ... encrypted aggregation)
  threshold_bfv.py            K-party threshold BFV (OpenFHE multiparty)
  dlp.py                      DLP commitments g^u in a 2048-bit safe-prime group, joint generator
  mpc_mpspdz.py               runs the K MP-SPDZ parties, reads their output and cost report
  mpc_mpyc.py                 MPyC driver (test backend)
  mnist.py                    MNIST download (MD5-checked), softmax regression, local SGD
  bench.py                    cost accounting: setup / offline / online, time and bytes
  consistency.py              placeholder: LogProof consistency proofs (to be added)
  params.py, data.py, reference.py
requirements.txt
```

## Limitations

* **Consistency proofs are not implemented yet.** The zero-knowledge LogProof
  with DLP linkage (slides 7–10), for client updates and for server masks, will
  be added later; no stand-in check runs in its place (see `consistency.py`).
  Until then a client whose ciphertext does not match its commitment is not
  rejected at registration: the aggregate check (phase 4) fails for its pairs,
  no server is blamed, and the round aborts.
* **Masks are reused across rounds by default.** Each server draws β once per
  pair and reuses it in every round (`--fresh-masks` draws new ones). With reused
  masks, subtracting two rounds' masked values reveals how each pairwise
  difference changed between those rounds.
* **`--mpc mpyc` is honest-majority only** (Shamir sharing, passive security).
  It does not meet the dishonest-majority requirement; use it for quick tests.
* All servers and MPC parties run on one machine, as separate processes.
* MASCOT is slow and communication-heavy: one round with 6 clients, 5 servers
  and d = 170 took about 8 minutes on a 4-core laptop.

## Installation

Everything runs on **Linux** (OpenFHE's Python wheels and MP-SPDZ are Linux
builds). Use either **native Ubuntu** (22.04 or 24.04) or **Windows with WSL 2**.
The commands are the same in both; the WSL-only steps are marked.

The instructions assume this layout (MP-SPDZ next to the repository is found
automatically; anywhere else, pass `--mp-spdz <path>`):
```
~/BTP/
  partB_trimmed_mean/     this repository
  MP-SPDZ/                MP-SPDZ, built in step 3
```

### 1. (WSL only) Install Ubuntu in WSL 2
In **PowerShell as Administrator**:
```powershell
wsl --install -d Ubuntu-24.04
```
Restart Windows, open **Ubuntu** from the Start menu and create a user.
Then, inside Ubuntu:

* **Work in the Linux home folder (`~`), not under `/mnt/c/...`.** Files on the
  Windows drive are much slower from WSL and can get Windows line endings or
  permission problems. Copy results to Windows at the end instead (step 8).
* **Give WSL enough memory for the MP-SPDZ build** (it can need 4–8 GB). If the
  build is killed, create `C:\Users\<you>\.wslconfig` with
  ```
  [wsl2]
  memory=8GB
  ```
  then run `wsl --shutdown` in PowerShell and reopen Ubuntu.

### 2. Get the code and create the Python environment
```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip libgmp-dev
mkdir -p ~/BTP && cd ~/BTP
git clone https://github.com/<your-user>/<your-repo>.git partB_trimmed_mean
cd partB_trimmed_mean
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import openfhe, mpyc, gmpy2, numpy, matplotlib; print('ok')"
```
* On **Ubuntu 22.04** OpenFHE needs the 22.04 wheel: `pip install openfhe==1.6.1.0.22.4`
  (then `pip install -r requirements.txt` again for the rest).
* Run `source ~/BTP/partB_trimmed_mean/.venv/bin/activate` in every new terminal.

### 3. Build MP-SPDZ (once, 15–30 minutes)
```bash
sudo apt install -y automake build-essential clang cmake libboost-dev \
  libboost-filesystem-dev libboost-iostreams-dev libboost-thread-dev \
  libntl-dev libsodium-dev libssl-dev libtool
cd ~/BTP
git clone https://github.com/data61/MP-SPDZ.git
cd MP-SPDZ
make setup
make -j4 mascot-party.x
ls -l mascot-party.x libSPDZ.so        # both must exist
Scripts/setup-ssl.sh 5                  # TLS keys for 5 parties (the driver also does this)
```

### 4. Let the MP-SPDZ binaries find their library
`mascot-party.x` is linked against `libSPDZ.so` in the MP-SPDZ folder. The
driver sets this itself; for running MP-SPDZ by hand, add to `~/.bashrc`:
```bash
export LD_LIBRARY_PATH=$HOME/BTP/MP-SPDZ:$HOME/BTP/MP-SPDZ/local/lib:$LD_LIBRARY_PATH
```

## Running

All commands below run from `~/BTP/partB_trimmed_mean` with the virtual
environment active. MNIST is downloaded on first use into `data/mnist/` and
checked against the official MD5 hashes.

### 5. Quick check (minutes)
```bash
# Python side only (MPyC test backend, no MP-SPDZ needed)
python run_partB.py --mpc mpyc --pool 4 --clients 6 --f 1 --rounds 1

# MASCOT, small, every MPC output compared with a plaintext reference
python run_partB.py --mp-spdz ~/BTP/MP-SPDZ --pool 4 --clients 6 --f 1 --rounds 1 --reveal-signs
```
Both must print `validation vs plaintext reference: selection + sums match = True`
(and, with `--reveal-signs`, `all ... MPC signs match = True`).

### 6. Training on MNIST (MASCOT, dishonest majority)
```bash
python run_partB.py --mp-spdz ~/BTP/MP-SPDZ --pool 7 --clients 6 --f 1 --rounds 3
python run_partB.py --mp-spdz ~/BTP/MP-SPDZ --pool 7 --clients 6 --f 1 --rounds 3 --byzantine 1
```
`--pool` sets the model size: 1 → 28×28 (d = 7,850), 2 → 14×14 (d = 1,970),
4 → 7×7 (d = 500), 7 → 4×4 (d = 170), 14 → 2×2 (d = 50). Each round prints the
test accuracy (and plain FedAvg for comparison) and a cost table; the model is
saved to `runtime/global_model.npy`.

Attack demos:
```bash
python run_partB.py --mp-spdz ~/BTP/MP-SPDZ --pool 7 --clients 6 --f 1 --rounds 1 --malicious-server 3
#   second-level check blames server(s) [3] -> ROUND ABORTED (exit code 2)
python run_partB.py --mp-spdz ~/BTP/MP-SPDZ --pool 7 --clients 6 --f 1 --rounds 1 --unmask-server 4
#   servers refuse to decrypt an unmasked ciphertext; blamed server(s) [4]
python run_partB.py --mp-spdz ~/BTP/MP-SPDZ --pool 7 --clients 6 --f 1 --rounds 1 --malicious-client 3
#   no LogProof yet: round aborts at phase 4, no server blamed, suspect client 3
```

### 7. Benchmarks: offline vs online, computation and communication
Every run prints, after each round and overall, a table with the time and the
data sent per stage, split into **setup** (once), **offline / preprocessing**
(client encryption and commitments; server masks, generated once and reused;
MP-SPDZ preprocessing) and **online** (everything else). `--bench-out` saves it
as JSON. Communication counts each published or sent object once, at its
serialized size (ciphertext ≈ 394 KB, partial decryption ≈ 198 KB, commitment
256 B). MP-SPDZ's own numbers are read from its `-v` report.

```bash
MP=~/BTP/MP-SPDZ
mkdir -p runtime/bench

# number of coordinates d
for p in 14 7 4 2; do
  python run_partB.py --mp-spdz $MP --pool $p --clients 6 --servers 5 --f 1 --rounds 1 --no-validate \
      --bench-out runtime/bench/coords_pool$p.json | tee runtime/bench/coords_pool$p.txt
done
# number of clients n
for n in 4 6 8 10; do
  python run_partB.py --mp-spdz $MP --pool 7 --clients $n --servers 5 --f 1 --rounds 1 --no-validate \
      --bench-out runtime/bench/clients_n$n.json | tee runtime/bench/clients_n$n.txt
done
# number of servers K
for k in 2 3 4 5; do
  python run_partB.py --mp-spdz $MP --pool 7 --clients 6 --servers $k --f 1 --rounds 1 --no-validate \
      --bench-out runtime/bench/servers_k$k.json | tee runtime/bench/servers_k$k.txt
done

# plots -> runtime/bench/plots/{coords,clients,servers,breakdown_clients_n6,summary_table}.png
python plot_bench.py
```
On a 4-core laptop the three sweeps take about 3–4 hours in total, most of it
the d = 1,970 run; drop `2` from the first loop to save about 1.5 hours.

### 8. (WSL only) Copy results to Windows
```bash
cp -r runtime/bench "/mnt/c/Users/<you>/Desktop/partB_results"
```
Windows paths with spaces need the quotes.

## Options
```
--clients N        clients (default 10)            --servers K     servers / MPC parties (default 5)
--f F              trim F per side (default 2)     --rounds R      training rounds (default 3)
--pool P           1, 2, 4, 7, 14 (model size, see step 6)
--byzantine B      first B clients send -5x their real update
--lr, --batch-size, --local-epochs   local SGD (defaults 0.05, 64, 1)
--mpc mp-spdz|mpyc MPC backend (default mp-spdz)
--mp-spdz DIR      MP-SPDZ folder (default ~/MP-SPDZ, or MP-SPDZ next to this folder)
--fresh-masks      new masks every round (default: masks reused)
--reveal-signs     also open the comparison bits and check them (testing)
--no-validate      skip the plaintext reference check (use when benchmarking)
--bench-out FILE   cost tables as JSON (default runtime/benchmark.json)
--malicious-client I / --malicious-server K / --unmask-server K   attack demos
--no-pre-decryption-check   demo only: turn off step 4a to show the leak it prevents
```

## Troubleshooting
| Message | Fix |
|---|---|
| `mascot-party.x not found` | build it (step 3) or pass `--mp-spdz <MP-SPDZ folder>` |
| `libSPDZ.so: cannot open shared object file` | `cd ~/BTP/MP-SPDZ && make -j4 libSPDZ.so mascot-party.x`, and step 4 |
| `ModuleNotFoundError: openfhe` | activate the venv; on Ubuntu 22.04 install `openfhe==1.6.1.0.22.4` |
| build killed / `c++: fatal error: Killed` (WSL) | give WSL more memory (step 1), then `make -j2 mascot-party.x` |
| `$'\r': command not found` | the file has Windows line endings: `sed -i 's/\r$//' <file>`; clone inside WSL, not on `C:` |
| cost table says `no offline/online split found` | MP-SPDZ did not print its breakdown; check `runtime/mpspdz_party0.log` |
