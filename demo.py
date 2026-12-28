"""Локальная демонстрация двух приложений."""
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

root = Path(__file__).resolve().parent
apps = [(8765, "uav_nav/app/server.py"), (8770, "uav_fleet/fleet/server.py")]
env = dict(os.environ, UAV_HOST="127.0.0.1", FLEET_HOST="127.0.0.1",
           UAV_PORT="8765", FLEET_PORT="8770", OLLAMA_URL="", ASR_URL="",
           UAV_NAV_PATH=str(root / "uav_nav"), FLEET_DATA=str(root / "uav_fleet/fleet/data"))
processes = []
try:
    for port, script in apps:
        p = subprocess.Popen([sys.executable, str(root / script), "--no-browser"], env=env)
        processes.append(p)
        url = f"http://127.0.0.1:{port}/"
        for _ in range(100):
            if p.poll() is not None:
                raise RuntimeError(f"Проверьте порт {port}")
            try:
                with urllib.request.urlopen(url, timeout=1):
                    break
            except OSError:
                time.sleep(.15)
        else:
            raise RuntimeError(url)
        print(url)
        if "--no-browser" not in sys.argv:
            webbrowser.open_new_tab(url)
    input("Нажмите Enter для остановки обоих приложений. ")
except KeyboardInterrupt:
    pass
finally:
    for p in processes:
        if p.poll() is None:
            p.terminate()
        p.wait()
