"""Restore publisher lesion annotations for the registered rice diagnostic."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from inspect_pakistan_tomato import fetch_range
from inspect_rice_field_sources import PIN, RAW, ROOT


PROTOCOL = ROOT / "configs/leafcheck_rice_annotated_region_v1.json"
MEMBERSHIP = PIN.parent / "leafcheck_rice_field_preflight.json"
ANNOTATED = "RiceLeafDiseaseBD/Annotated images ( visual with labels)"


def main(output):
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(PROTOCOL.read_text())
    source = json.loads(PIN.read_text())
    blob = MEMBERSHIP.read_bytes()
    if sha256(blob).hexdigest() != protocol["sample_sha256"]:
        raise ValueError("The fixed rice diagnostic sample changed")
    rows = json.loads(blob)["records"]
    cases = [row for row in rows if row["screen"] == "unassigned" and row["folder_label"] in protocol["classes"]]
    tail = (RAW / "riceleafdiseasebd-v3.zip.index").read_bytes()
    if sha256(tail).hexdigest() != source["directory_sha256"]:
        raise ValueError("Publisher ZIP directory changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        work = Path(scratch)
        zip_path = work / "indexed.zip"
        with zip_path.open("wb") as stream:
            stream.seek(source["archive_size"] - len(tail))
            stream.write(tail)
        with ZipFile(zip_path) as archive:
            archive_rows = sorted(archive.infolist(), key=lambda row: row.header_offset)
            stops = {a.header_offset: b.header_offset for a, b in zip(archive_rows, archive_rows[1:])}
            members = []
            for row in cases:
                filename = Path(row["archive_member"]).name
                folder = f"{ANNOTATED}/{row['folder_label']}"
                text = archive.getinfo(f"{folder}/labels/{Path(filename).stem}.txt")
                image = archive.getinfo(f"{folder}/visuals/{filename}")
                members.append((text, image))

        def fetch(member):
            start, stop = member.header_offset, stops[member.header_offset]
            if not 0 < stop - start < 20_000_000:
                raise ValueError(f"Unexpected source ZIP range {member.filename}")
            piece = work / f"{start}.range"
            fetch_range(source, start, stop, piece)
            return start, piece.read_bytes()

        with ThreadPoolExecutor(max_workers=5) as pool, zip_path.open("r+b") as stream:
            for offset, data in pool.map(fetch, [member for pair in members for member in pair]):
                stream.seek(offset)
                stream.write(data)
        result = []
        staging = work / "receipt"
        staging.mkdir()
        with ZipFile(zip_path) as archive:
            for row, (label, overlay) in zip(cases, members, strict=True):
                data = archive.read(label)
                annotations = []
                for line in data.decode("utf-8").splitlines():
                    index, *box = line.split()
                    if int(index) != protocol["classes"][row["folder_label"]] or len(box) != 4:
                        raise ValueError(f"Unexpected label format in {label.filename}")
                    coords = [float(value) for value in box]
                    if not all(0 < value <= 1 for value in coords):
                        raise ValueError(f"Invalid normalized box in {label.filename}")
                    annotations.append(coords)
                if not annotations:
                    raise ValueError(f"Missing lesion box in {label.filename}")
                name = row["sha256"] + "-publisher-overlay.jpg"
                image = archive.read(overlay)
                (staging / name).write_bytes(image)
                result.append({"photo_sha256": row["sha256"], "label_member": label.filename, "annotations": annotations,
                               "annotation_sha256": sha256(data).hexdigest(), "visual_witness": name,
                               "visual_witness_sha256": sha256(image).hexdigest()})
        (staging / "labels.json").write_text(json.dumps({"sample_sha256": protocol["sample_sha256"],
                                                        "records": result}, indent=2) + "\n")
        staging.rename(output)
    print(f"Restored {len(result)} verified lesion label files and reference overlays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output.resolve())
