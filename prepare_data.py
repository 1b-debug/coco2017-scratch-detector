"""Download and extract the COCO 2017 validation assets."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
IMAGE_ARCHIVE = "val2017.zip"
ANNOTATION_ARCHIVE = "annotations_trainval2017.zip"
ANNOTATION_FILE = "annotations/instances_val2017.json"
SOURCE = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATION_MIRROR = "https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/main"
SHA256 = {
    IMAGE_ARCHIVE: "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
    ANNOTATION_ARCHIVE: "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
}


def verify(path, original_name):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
    if hasher.hexdigest() != SHA256[original_name]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(url, archive, fallback_url=None):
    if archive.exists():
        verify(archive, archive.name)
        return
    temporary = archive.with_suffix(".zip.part")
    print(f"Downloading {archive.name} ...", flush=True)
    try:
        with urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            copyfileobj(source, target)
    except (URLError, TimeoutError):
        if fallback_url is None:
            raise
        print(f"Trying the checksum-verified mirror for {archive.name} ...", flush=True)
        with urlopen(fallback_url, timeout=60) as source, temporary.open("wb") as target:
            copyfileobj(source, target)
    verify(temporary, archive.name)
    temporary.replace(archive)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--base-url", default=SOURCE, help="COCO host or mirror root")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)

    base = args.base_url.rstrip("/")
    fetch(f"{base}/zips/{IMAGE_ARCHIVE}", args.data / IMAGE_ARCHIVE)
    fetch(f"{base}/annotations/{ANNOTATION_ARCHIVE}", args.data / ANNOTATION_ARCHIVE,
          f"{ANNOTATION_MIRROR}/{ANNOTATION_ARCHIVE}")

    with ZipFile(args.data / IMAGE_ARCHIVE) as archive:
        images = [name for name in archive.namelist() if name.startswith("val2017/") and name.endswith(".jpg")]
        if len(images) != 5000:
            raise ValueError(f"Expected 5,000 COCO validation images, found {len(images)}")
        (args.data / "val2017").mkdir(exist_ok=True)
        for name in images:
            target = args.data / "val2017" / Path(name).name
            if not target.exists() or target.stat().st_size != archive.getinfo(name).file_size:
                target.write_bytes(archive.read(name))

    with ZipFile(args.data / ANNOTATION_ARCHIVE) as archive:
        annotation = args.data / ANNOTATION_FILE
        annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_bytes(archive.read(ANNOTATION_FILE))
    print(f"Ready: {args.data.resolve()}")


if __name__ == "__main__":
    main()
