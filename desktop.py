"""Optional development host. Requires pywebview in the selected environment."""
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

def main():
    import webview
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    process=subprocess.Popen([sys.executable,"-m","streamlit","run","app.py",
        "--server.headless=true","--server.address=127.0.0.1",f"--server.port={port}",
        "--server.fileWatcherType=none"],cwd=Path(__file__).resolve().parent)
    try:
        until=time.monotonic()+60
        while time.monotonic()<until:
            if process.poll() is not None:
                raise RuntimeError("Streamlit stopped during startup.")
            try:
                with urlopen(url+"/_stcore/health",timeout=1) as response:
                    if response.status==200:
                        break
            except OSError:
                time.sleep(.25)
        else:
            raise TimeoutError("Local app did not become ready.")
        webview.settings["ALLOW_DOWNLOADS"]=True
        webview.create_window("CoreFlood Lab",url,width=1440,height=920,min_size=(1024,700))
        webview.start()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
if __name__=="__main__":
    main()
