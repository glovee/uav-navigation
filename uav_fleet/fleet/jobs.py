"""Очередь расчётов полётов: пул процессов (один полёт ~20-30 с на ядро), результаты на диск."""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .registry import DATA

RESULTS = DATA / "results"


def _worker(cfg: dict) -> dict:  # выполняется в дочернем процессе
    from uavnav.simulation import SimConfig, run
    return run(SimConfig(**cfg))


SUMMARY_KEYS = ("outcome", "reason", "flight_time", "min_clearance", "max_nav_error", "max_ref_deviation",
                "gnss_lost_time", "path_length", "final_nav_error", "wall_time")


class JobManager:
    def __init__(self, on_done, workers: int | None = None):
        self.on_done = on_done  # on_done(job: dict, result: dict | None)
        self.pool = ProcessPoolExecutor(max_workers=workers or max(2, min(8, (os.cpu_count() or 4) - 2)))
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.counter = 0
        RESULTS.mkdir(parents=True, exist_ok=True)

    def submit(self, uid: str, cfg: dict, kind: str = "main", label: str = "", parent: str | None = None) -> str:
        with self.lock:
            self.counter += 1
            jid = f"J{int(time.time()) % 10 ** 7:07d}-{self.counter}"
            job = {"id": jid, "uid": uid, "kind": kind, "label": label, "parent": parent, "cfg": cfg,
                   "status": "queued", "t_submit": time.time(), "summary": None, "error": None}
            self.jobs[jid] = job
        fut = self.pool.submit(_worker, cfg)
        fut.add_done_callback(lambda f, j=job: self._finished(j, f))
        return jid

    def _finished(self, job: dict, fut) -> None:
        res = None
        try:
            res = fut.result()
            job["summary"] = {k: res.get(k) for k in SUMMARY_KEYS}
            (RESULTS / f"{job['id']}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            job["status"] = "done"
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"
        try:
            self.on_done(job, res)
        except Exception:  # noqa: BLE001 - ошибка диалога не должна ломать очередь
            traceback.print_exc()

    def load_result(self, jid: str) -> dict | None:
        p = RESULTS / f"{Path(jid).name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def stats(self) -> dict:
        with self.lock:
            st = [j["status"] for j in self.jobs.values()]
        return {"queued": st.count("queued"), "done": st.count("done"), "error": st.count("error"),
                "workers": self.pool._max_workers}
