"""Phase 6 backend for QUICK TESTS ONLY: MPyC (Shamir sharing).

MPyC is secure only with an HONEST MAJORITY of servers (passive security),
so it does NOT meet the dishonest-majority requirement. Use the default
MP-SPDZ MASCOT backend (mpc_mpspdz.py) for real runs.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent


def run_selection(runtime, n, f, pairs, y, betas, reveal_signs=False, log=print):
    rt = Path(runtime)
    (rt / "public").mkdir(parents=True, exist_ok=True)
    K = betas.shape[0]
    np.save(rt / "public" / "masked_y.npy", y)
    for k in range(K):
        (rt / "servers" / f"server_{k}").mkdir(parents=True, exist_ok=True)
        np.save(rt / "servers" / f"server_{k}" / "beta.npy", betas[k])
    (rt / "public" / "mpc_public.json").write_text(json.dumps({
        "n": n, "f": f, "d": int(y.shape[1]), "pairs": [list(p) for p in pairs],
        "num_servers": K, "secint_bits": 48, "reveal_signs": reveal_signs}))
    out_file = rt / "public" / "mpc_output.json"
    out_file.unlink(missing_ok=True)
    log(f"  MPyC (honest-majority, test only): {K} local parties")
    base_port = random.randrange(20000, 60000, 10)     # fresh ports each round
    subprocess.run([sys.executable, str(HERE / "mpc_trimmed_mean.py"), f"-M{K}", "-B", str(base_port),
                    "--runtime", str(rt), "--no-log"], check=True, cwd=HERE)
    out = json.loads(out_file.read_text())
    s = np.array(out["s"], dtype=np.int64)
    signs = np.array(out["signs"], dtype=np.int64) if reveal_signs else None
    return s, signs
