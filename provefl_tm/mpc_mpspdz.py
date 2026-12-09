"""Phase 6 backend: MP-SPDZ with MASCOT (dishonest majority, malicious security with abort).

One MP-SPDZ party per aggregation server. Each server k writes only its own
masks beta_k to Player-Data/Input-P<k>-0. The public masked values y go to
Programs/Public-Input/<program>, which every party reads (here they share
one machine, so one file). The program is mpspdz/trimmed_mean_select.mpc.
"""
import itertools
import os
import re
import shutil
import time
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
PROGRAM = "trimmed_mean_select"


def _write_inputs(mp, name, y, betas):
    pdata = mp / "Player-Data"
    pdata.mkdir(exist_ok=True)
    for k in range(betas.shape[0]):
        (pdata / f"Input-P{k}-0").write_text(" ".join(map(str, betas[k].ravel().tolist())) + "\n")
    pub = mp / "Programs" / "Public-Input"
    pub.mkdir(parents=True, exist_ok=True)
    (pub / name).write_text(" ".join(map(str, y.ravel().tolist())) + "\n")


def _ensure_ssl(mp, K):
    if not all((mp / "Player-Data" / f"P{k}.pem").exists() for k in range(K)):
        subprocess.run(["Scripts/setup-ssl.sh", str(K)], cwd=mp, check=True)


PROTOCOLS = {   # name -> (binary, compile flags); both are malicious + dishonest majority
    "mascot": ("mascot-party.x", ["-F", "64"]),     # prime field, OT-based (MASCOT)
    "spdz2k": ("spdz2k-party.x", ["-R", "64"]),     # ring Z_2^64, usually much faster comparisons
}


def _compile(mp, n, f, d, K, reveal_signs, flags):
    src = HERE / "mpspdz" / f"{PROGRAM}.mpc"
    dst = mp / "Programs" / "Source" / f"{PROGRAM}.mpc"
    if not dst.exists() or dst.read_bytes() != src.read_bytes():
        shutil.copy(src, dst)
    args = [str(n), str(f), str(d), str(K), str(int(reveal_signs))]
    name = "-".join([PROGRAM] + args)
    stamp = mp / "Programs" / "Schedules" / f"{name}.flags"
    same_flags = stamp.exists() and stamp.read_text() == " ".join(flags)
    sched = mp / "Programs" / "Schedules" / f"{name}.sch"
    if not same_flags or not sched.exists() or sched.stat().st_mtime < dst.stat().st_mtime:
        subprocess.run(["./compile.py"] + flags + [PROGRAM] + args, cwd=mp, check=True,
                       stdout=subprocess.DEVNULL)
        stamp.write_text(" ".join(flags))
    return name


def _vec(text):
    return [int(v) for v in re.findall(r"-?\d+", text)]


def run_selection(mp_spdz_dir, n, f, pairs, y, betas, reveal_signs=False, port=14000, log=print,
                  protocol="mascot", edabits=False):
    """Returns (s: n x d int array, signs: P x d array or None)."""
    mp = Path(mp_spdz_dir).expanduser().resolve()
    binary, flags = PROTOCOLS[protocol]
    flags = flags + (["-Y"] if edabits else [])
    if not (mp / binary).exists() and (HERE.parent / "MP-SPDZ" / binary).exists():
        mp = HERE.parent / "MP-SPDZ"          # MP-SPDZ next to this folder
    if not (mp / binary).exists():
        raise FileNotFoundError(f"{mp}/{binary} not found: build it with `make -j4 {binary}`")
    K, P, d = betas.shape
    expected = [list(p) for p in itertools.combinations(range(n), 2)]
    if [list(p) for p in pairs] != expected:
        raise ValueError("pairs must be itertools.combinations(range(n), 2) order")

    _ensure_ssl(mp, K)
    name = _compile(mp, n, f, d, K, reveal_signs, flags)
    _write_inputs(mp, name, y, betas)
    log(f"  MP-SPDZ: running {K} {binary} processes for {name} (compiled with {' '.join(flags)})")
    # mascot-party.x is linked against libSPDZ.so in the MP-SPDZ folder
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(
        [str(mp), str(mp / "local" / "lib")] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    procs = []
    for k in range(K):
        procs.append(subprocess.Popen(
            [f"./{binary}", "-N", str(K), "-p", str(k), "-pn", str(port), "-v", name],
            cwd=mp, env=env, stdout=subprocess.PIPE if k == 0 else subprocess.DEVNULL,
            stderr=subprocess.PIPE, text=True))
    t0 = time.perf_counter()
    out0, err0 = procs[0].communicate()
    errs = [err0] + [p.communicate()[1] for p in procs[1:]]
    wall = time.perf_counter() - t0
    if any(p.returncode != 0 for p in procs):
        raise RuntimeError("MP-SPDZ failed (an abort here means a party misbehaved or a "
                           "MAC check failed):\n" + "\n".join(e[-2000:] for e in errs if e))
    (HERE / "runtime").mkdir(exist_ok=True)
    (HERE / "runtime" / "mpspdz_party0.log").write_text(out0 + "\n" + err0)

    s = np.zeros((n, d), dtype=np.int64)
    signs = np.zeros((P, d), dtype=np.int64) if reveal_signs else None
    pair_index = {tuple(p): i for i, p in enumerate(expected)}
    for line in out0.splitlines():
        if line.startswith("S "):
            head, rest = line[2:].split(" ", 1)
            s[int(head)] = _vec(rest)
        elif reveal_signs and line.startswith("SIGN "):
            a, b, rest = line[5:].split(" ", 2)
            signs[pair_index[(int(a), int(b))]] = _vec(rest)
    stats = parse_stats(err0)
    stats["wall_seconds"] = wall
    stats["log"] = str(HERE / "runtime" / "mpspdz_party0.log")
    return s, signs, stats


_NUM = r"([0-9.eE+-]+)"


def parse_stats(err):
    """Read MP-SPDZ's own cost report (party 0, run with -v)."""
    st = {}
    m = re.search(r"Spent " + _NUM + r" seconds(?: \(" + _NUM + r" MB, (\d+) rounds\))? on the online phase "
                  r"and " + _NUM + r" seconds(?: \(" + _NUM + r" MB, (\d+) rounds\))? on the preprocessing", err)
    if not m:   # multi-threaded wording
        m = re.search(r"spent a total of " + _NUM + r" seconds(?: \(" + _NUM + r" MB, (\d+) rounds\))? on the "
                      r"online phase, " + _NUM + r" seconds(?: \(" + _NUM + r" MB, (\d+) rounds\))? on the "
                      r"preprocessing", err)
    if m:
        st["online_seconds"] = float(m.group(1))
        st["online_mb_party0"] = float(m.group(2) or 0)
        st["online_rounds"] = int(m.group(3) or 0)
        st["offline_seconds"] = float(m.group(4))
        st["offline_mb_party0"] = float(m.group(5) or 0)
        st["offline_rounds"] = int(m.group(6) or 0)
    m = re.search(r"Time = " + _NUM + r" seconds", err)
    if m:
        st["time_seconds"] = float(m.group(1))
    m = re.search(r"Data sent = " + _NUM + r" MB in ~(\d+) rounds", err)
    if m:
        st["data_sent_mb_party0"], st["rounds_party0"] = float(m.group(1)), int(m.group(2))
    m = re.search(r"Global data sent = " + _NUM + r" MB", err)
    if m:
        st["global_data_mb"] = float(m.group(1))
    return st
