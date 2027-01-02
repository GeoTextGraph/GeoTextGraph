"""Download and decompress the DBpedia 2016-04 English TTL files used by the pipeline.

Usage:
    python -m geotextgraph.data.download
    python -m geotextgraph.data.download --out data/dbpedia --keep-archives
"""

import argparse
import bz2
import http.client
import shutil
import urllib.error
import urllib.request
from pathlib import Path

FILES = (
    "geo_coordinates_mappingbased_en.ttl.bz2",
    "mappingbased_objects_en.ttl.bz2",
    "mappingbased_literals_en.ttl.bz2",
    "instance_types_en.ttl.bz2",
    "instance_types_transitive_en.ttl.bz2",
    "short_abstracts_en.ttl.bz2",
)

MIRRORS = (
    "https://downloads.dbpedia.org/2016-04/core-i18n/en/",
    "https://web.archive.org/web/20250115000000id_/https://downloads.dbpedia.org/2016-04/core-i18n/en/",
)


def download_file(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "GeoTextGraph/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def decompress_bz2(src, dest):
    with bz2.open(src, "rb") as fin, open(dest, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/dbpedia"))
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for archive_name in FILES:
        ttl_name = archive_name[:-4]
        ttl_path = args.out / ttl_name
        archive_path = args.out / archive_name
        if ttl_path.exists():
            print(f"[skip] {ttl_path} already exists", flush=True)
            continue

        if not archive_path.exists():
            downloaded = False
            for base in MIRRORS:
                url = base + archive_name
                tmp_path = archive_path.with_suffix(".bz2.part")
                print(f"[download] {url}", flush=True)
                try:
                    download_file(url, tmp_path)
                    tmp_path.replace(archive_path)
                    downloaded = True
                    break
                except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
                    print(f"[warn] failed from {base}: {exc}", flush=True)
                    if tmp_path.exists():
                        tmp_path.unlink()
            if not downloaded:
                raise RuntimeError(f"Could not download {archive_name} from any mirror")

        print(f"[extract] {archive_path} -> {ttl_path}", flush=True)
        tmp_ttl = ttl_path.with_suffix(".ttl.part")
        decompress_bz2(archive_path, tmp_ttl)
        tmp_ttl.replace(ttl_path)
        if not args.keep_archives:
            archive_path.unlink()
        print(f"[done] {ttl_path} ({ttl_path.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
