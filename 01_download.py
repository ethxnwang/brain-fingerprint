"""Download the EEG we need from OpenNeuro dataset ds007554 (licence: CC0, public domain).

30 people, up to 3 sessions each. We take two of the seven tasks:
  nback        = a memory task
  motorimagery = imagining moving your right arm
Run:  uv run python 01_download.py      (about 0.6 GB; safe to re-run, it skips finished files)
"""
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SERVER = "https://s3.amazonaws.com/openneuro.org/"
TASKS = ("nback", "motorimagery")
DATA = Path(__file__).parent / "data"


def fetch(url, tries=6):
    """Get a web address, waiting and retrying if the connection drops."""
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def list_files():
    """Ask the server which files really exist (some sessions are missing)."""
    found, token = [], None
    while True:
        url = SERVER + "?list-type=2&max-keys=1000&prefix=ds007554/sub-"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        page = fetch(url).decode()
        found += re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", page)
        more = re.search(r"<NextContinuationToken>(.*?)<", page)
        if not more:
            return [(k, int(s)) for k, s in found
                    if any(k.endswith(f"task-{t}_eeg.edf") for t in TASKS)]
        token = more[1]


def save(item):
    key, size = item
    path = DATA / Path(key).name
    if not (path.exists() and path.stat().st_size == size):
        path.write_bytes(fetch(SERVER + urllib.parse.quote(key)))
    assert path.stat().st_size == size, f"incomplete download: {path.name}"


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    files = list_files()
    print(f"{len(files)} files, {sum(s for _, s in files) / 1e6:.0f} MB")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(save, files))
    print("done, all sizes match")
