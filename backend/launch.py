import threading
import time
import urllib.request
import webbrowser

import uvicorn

PORT = 8772


def open_browser():
    url = f"http://127.0.0.1:{PORT}/"
    for _ in range(40):
        try:
            with urllib.request.urlopen(url, timeout=1):
                webbrowser.open(url)
            return
        except OSError:
            time.sleep(0.25)


if __name__ == "__main__":
    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run("backend.api:app", host="127.0.0.1", port=PORT, access_log=False)
