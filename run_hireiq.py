"""One-command local launcher for the API and Streamlit, using the current Python."""
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent

def main():
    os.chdir(ROOT)
    env = dict(os.environ, HIREIQ_API_URL="http://127.0.0.1:8000")
    api = subprocess.Popen([sys.executable,"-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","8000"],env=env)
    ui = None
    try:
        for _ in range(100):
            if api.poll() is not None:
                raise RuntimeError("API could not start. Check terminal output and port 8000.")
            try:
                with urllib.request.urlopen(env["HIREIQ_API_URL"]+"/health",timeout=1) as r:
                    if r.status==200: break
            except OSError: pass
            time.sleep(.5)
        else:
            raise RuntimeError("API startup timed out")
        print("Swagger: http://127.0.0.1:8000/docs",flush=True)
        ui=subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.address","127.0.0.1","--server.port","8501"],env=env)
        while api.poll() is None and ui.poll() is None:
            time.sleep(.5)
        return api.poll() or ui.poll() or 0
    except KeyboardInterrupt:
        return 0
    finally:
        for p in (ui,api):
            if p and p.poll() is None:
                p.terminate()
                try: p.wait(timeout=5)
                except subprocess.TimeoutExpired: p.kill(); p.wait()

if __name__=="__main__":
    sys.exit(main())
