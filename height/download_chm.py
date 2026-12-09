from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "data" / "chm"
URL = ("https://geoportaal.maaruum.ee/index.php?lang_id=2&plugin_act=otsing"
       "&andmetyyp=tk_korgusmudelid&dl=1&f={}&page_id=664")
FILES = ["CHM_2022_suvi.tif", "CHM_2023_suvi.tif", "CHM_2020_suvi.tif"]


def download(name):
    dst = OUT / name
    part = dst.with_suffix(".tif.part")
    size = int(requests.head(URL.format(name), timeout=60, allow_redirects=True).headers["Content-Length"])
    if dst.exists() and dst.stat().st_size == size:
        print(f"{name}: already downloaded", flush=True)
        return
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(URL.format(name), headers=headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        if have and r.status_code != 206:  # server ignored Range: start over
            have = 0
        with open(part, "ab" if have else "wb") as fh:
            done = have
            for chunk in r.iter_content(chunk_size=8 << 20):
                fh.write(chunk)
                done += len(chunk)
                if done % (256 << 20) < (8 << 20):
                    print(f"  {name}: {done / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True)
    if part.stat().st_size != size:
        raise RuntimeError(f"{name}: incomplete ({part.stat().st_size} of {size} bytes), run again to resume")
    part.replace(dst)
    print(f"{name}: done", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name)


if __name__ == "__main__":
    main()
