"""Cost accounting: computation time and communication, split into
setup (once), preprocessing/offline (data-independent, per round) and online.

Communication model (state it in the report): every object a party publishes
on the bulletin board or sends to the decryption combiner is counted ONCE, at
its serialized size. A real broadcast to the other K-1 servers costs up to
(K-1) times the published bytes. MP-SPDZ numbers come from MP-SPDZ itself
(run with -v): its offline/online split is for party 0, and "global" is the
total over all parties.
"""
import json
import time
from collections import OrderedDict
from contextlib import contextmanager

PHASES = ("setup", "offline", "online")


class Cost:
    def __init__(self):
        self.rows = OrderedDict()      # (phase, stage) -> {"seconds", "bytes", "note"}

    def _row(self, phase, stage):
        assert phase in PHASES, phase
        return self.rows.setdefault((phase, stage), {"seconds": 0.0, "bytes": 0, "note": ""})

    @contextmanager
    def timer(self, phase, stage):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._row(phase, stage)["seconds"] += time.perf_counter() - t0

    def add_time(self, phase, stage, seconds):
        self._row(phase, stage)["seconds"] += seconds

    def add_bytes(self, phase, stage, nbytes, note=None):
        r = self._row(phase, stage)
        r["bytes"] += int(nbytes)
        if note:
            r["note"] = note

    def note(self, phase, stage, text):
        self._row(phase, stage)["note"] = text

    def totals(self):
        out = {p: {"seconds": 0.0, "bytes": 0} for p in PHASES}
        for (p, _), r in self.rows.items():
            out[p]["seconds"] += r["seconds"]
            out[p]["bytes"] += r["bytes"]
        return out

    def table(self, title):
        lines = [title, f"  {'phase':8s} {'stage':52s} {'time (s)':>10s} {'comm (MB)':>11s}"]
        for p in PHASES:
            for (ph, st), r in self.rows.items():
                if ph == p:
                    lines.append(f"  {ph:8s} {st:52s} {r['seconds']:10.2f} {r['bytes'] / 1e6:11.2f}"
                                 + (f"   {r['note']}" if r["note"] else ""))
        tot = self.totals()
        for p in PHASES:
            lines.append(f"  {'TOTAL':8s} {p:52s} {tot[p]['seconds']:10.2f} {tot[p]['bytes'] / 1e6:11.2f}")
        return "\n".join(lines)

    def to_dict(self):
        return {"rows": [{"phase": p, "stage": s, **r} for (p, s), r in self.rows.items()],
                "totals": self.totals()}

    def merge(self, other):
        for (p, s), r in other.rows.items():
            row = self._row(p, s)
            row["seconds"] += r["seconds"]
            row["bytes"] += r["bytes"]
            row["note"] = r["note"] or row["note"]


def save(path, per_round, overall, meta):
    with open(path, "w") as fh:
        json.dump({"meta": meta, "overall": overall.to_dict(),
                   "rounds": [c.to_dict() for c in per_round]}, fh, indent=2)
