#!/usr/bin/env python3
"""Download the five files in the pinned GLID Zenodo release; Linux/macOS, Python 3.8+, and curl."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote
import stat
import zipfile


def download_glid() -> None:
    """Resume downloads, verify publisher size/MD5, and finalize each file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show the plan without creating files or downloading.")
    parser.add_argument("--output", type=Path,
                        default=Path("/hpc/group/mcadoolab/nr203/Nhooja_Projects/data_GLID__"))
    args = parser.parse_args()
    # Pinned record 14838695: publisher byte lengths and MD5 fingerprints.
    files = [
        ("metadata", "Optical_images_source.xlsx", 11388, "cbffd554255922a77c1db6aa2a9154d8"),
        ("annotations", "GLID_annotation.zip", 3132213, "ed9acd9a6d1a03c97af8d932854cb246"),
        ("validation", "val.zip", 1086525379, "8d7ef2ea053a5b71a10807cb68dacaa4"),
        ("test", "Transferability validation.zip", 319120406, "4865b647a90abdac05db5735ff97e7bd"),
        ("data", "GLID.rar", 7086335388, "8970a7860537a68e10ae4d3b43c18537"),
    ]
    print(f"Destination: {args.output}", flush=True)
    for role, name, size, _ in files:
        print(f"  {role}/{name}: {size:,} bytes", flush=True)
    if args.dry_run:
        return
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is required; install or load it using your cluster environment.")
    args.output.mkdir(parents=True, exist_ok=True)
    # Keep a lock file in place; the OS releases the lock on exit/interruption.
    with (args.output / ".download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another downloader is using this folder.") from None
        for index, (role, name, size, expected) in enumerate(files, start=1):
            folder = args.output / role
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / name
            part = folder / (name + ".part")
            print(f"\n[{index}/{len(files)}] {name}", flush=True)
            if target.exists():
                with target.open("rb") as source:
                    digest = hashlib.md5()
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                    actual = digest.hexdigest()
                if target.stat().st_size != size or actual != expected:
                    raise RuntimeError(f"Existing file failed verification: {target}. "
                                       "Move it aside before rerunning; it was preserved.")
                print("Already verified; skipping.", flush=True)
                continue
            for attempt in range(1, 4):
                if part.exists() and part.stat().st_size > size:
                    print("Oversized temporary file; restarting it.", flush=True)
                    part.unlink()
                offset = part.stat().st_size if part.exists() else 0
                # Allow room for this remaining download, plus a 1 GiB reserve.
                if shutil.disk_usage(args.output).free < size - offset + 1024**3:
                    raise RuntimeError("Insufficient free disk space; partial data preserved.")
                if offset < size:
                    url = "https://zenodo.org/records/14838695/files/" + quote(name, safe="") + "?download=1"
                    print(f"Attempt {attempt}/3; resuming at {offset:,} bytes.", flush=True)
                    result = subprocess.run([
                        curl, "--location", "--fail", "--show-error", "--progress-bar",
                        "--continue-at", "-", "--retry", "8",
                        "--retry-max-time", "1800", "--connect-timeout", "30",
                        "--speed-limit", "1", "--speed-time", "120",
                        "--output", str(part), url,
                    ], check=False)
                    if result.returncode != 0:
                        if result.returncode in (33, 36):
                            print("Server refused resumption; restarting temporary file.", flush=True)
                            part.unlink(missing_ok=True)
                            continue
                        # Exit cleanly on exhausted retries; rerun the same command to resume.
                        raise RuntimeError(f"curl exited {result.returncode}; rerun to resume {part}.")
                print("Checking complete file size and MD5...", flush=True)
                with part.open("rb") as source:
                    digest = hashlib.md5()
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                    actual = digest.hexdigest()
                if part.stat().st_size == size and actual == expected:
                    part.replace(target)
                    print(f"VERIFIED: {target}", flush=True)
                    break
                print("Verification failed; discarding temporary file and retrying.", flush=True)
                part.unlink()
            else:
                raise RuntimeError(f"Verification failed three times: {name}")
    print("\nSUCCESS: All five GLID files verified. Archives remain unextracted.", flush=True)


def extract_glid_zip(archive_path: Path, output_dir: Path) -> Path:
    """Extract to a new folder, preserving filenames and contents."""
    archive_path = Path(archive_path).expanduser().resolve(strict=True)
    output_dir = Path(output_dir).expanduser().resolve()

    if output_dir.exists():
        raise FileExistsError(f"Choose a new extraction folder: {output_dir}")

    if not zipfile.is_zipfile(archive_path):
        raise ValueError(f"Not a ZIP archive: {archive_path}")

    with zipfile.ZipFile(archive_path, "r") as archive:
        members = archive.infolist()
        seen = set()

        for member in members:
            target = (output_dir / member.filename).resolve()

            if output_dir not in target.parents or target in seen:
                raise ValueError(f"Unsafe or duplicate path: {member.filename}")

            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Symbolic link: {member.filename}")

            seen.add(target)

        required_bytes = sum(member.file_size for member in members)
        output_dir.parent.mkdir(parents=True, exist_ok=True)

        if shutil.disk_usage(output_dir.parent).free < required_bytes + 1024**3:
            raise OSError("Insufficient space for extraction plus 1 GiB reserve.")

        print(f"Extracting {len(members):,} entries.")
        output_dir.mkdir()
        archive.extractall(output_dir)

    print(f"Extracted to: {output_dir}")
    return output_dir

def extract_glid_rar(archive_path: Path, output_dir: Path) -> Path:
    archive_path = Path(archive_path).resolve(strict=True)
    output_dir = Path(output_dir).resolve()

    if archive_path.suffix.lower() != ".rar":
        raise ValueError(f"Expected a RAR file: {archive_path}")

    if output_dir.exists():
        raise FileExistsError(f"Choose a new extraction folder: {output_dir}")

    unrar = shutil.which("unrar")
    seven_zip = shutil.which("7z") or shutil.which("7zz")
    if unrar:
        command = [unrar, "x", "-o-", str(archive_path), str(output_dir) + "/"]
    elif seven_zip:
        command = [seven_zip, "x", "-aos", str(archive_path), f"-o{output_dir}"]
    else:
        raise RuntimeError("Neither unrar nor 7z is available on this node.")

    output_dir.mkdir(parents=True)
    subprocess.run(command, check=True)

    print(f"Extracted to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    file = Path("/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/data/GLID.rar")
    outfile = Path('/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery/data_GLID__/data/extracted')

    extract_glid_rar(archive_path=file, output_dir=outfile)
    # root = Path("/hpc/group/mcadoolab/nr203/Nhooja_Projects/data_GLID__")

    # archives = sorted(root.rglob("*.zip"))

    # for file in archives:
    #     if file.is_file():
    #         if file != "/hpc/group/mcadoolab/nr203/Nhooja_Projects/data_GLID__/validation/val.zip":
    #             extract_glid_zip(
    #                 archive_path=file,
    #                 output_dir=file.parent / file.stem / "extracted",
    #             )