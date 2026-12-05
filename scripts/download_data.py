"""Download HetRec 2011 Last.fm-2k from GroupLens into ./data."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"
NEEDED = ["user_artists.dat", "artists.dat", "tags.dat", "user_taggedartists-timestamps.dat", "readme.txt"]

def main() -> None:
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in z.namelist():
        base = Path(name).name
        if base in NEEDED:
            (out / base).write_bytes(z.read(name))
            print("  wrote", out / base)

if __name__ == "__main__":
    main()
