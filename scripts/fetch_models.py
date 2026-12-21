"""Plan or download pinned Qwen files and fully verify them before use."""
from __future__ import annotations

import argparse
from http.client import HTTPException
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scripts import model_check


class HubRedirect(HTTPRedirectHandler):
    """Allow only HTTPS redirects within the Hub and its file delivery domains."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        host = target.hostname or ""
        if (target.scheme != "https" or target.username is not None or
                target.port not in (None, 443) or
                not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("Unexpected checkpoint redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _url(entry, item):
    name, revision, source = item["name"], entry["revision"], entry["source"]
    if (not re.fullmatch(r"Qwen/[a-zA-Z0-9_.-]+", source)
            or not re.fullmatch("[0-9a-f]{40}", revision)
            or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)
            or item["size"] <= 0):
        raise ValueError("Invalid checkpoint manifest entry")
    return f"https://huggingface.co/{source}/resolve/{revision}/{name}"


def _verified(path, item):
    return (path.stat().st_size == item["size"]
            and model_check.checksum(path, item) == item.get("sha256", item.get("git_blob")))


def _fetch(opener, folder, entry, item):
    url = _url(entry, item)
    final = folder / item["name"]
    part = final.with_name(final.name + ".part")
    for path in (final, part):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Unsafe destination: {path.name}")
    if final.exists():
        if not _verified(final, item):
            raise ValueError(f"Existing file differs, left unchanged: {final.name}")
        return
    total = item["size"]
    offset = part.stat().st_size if part.exists() else 0
    if offset > total or (part.exists() and part.stat().st_nlink != 1):
        raise ValueError(f"Inspect existing partial file: {part.name}")
    if offset < total:
        request = Request(url, headers={"Accept-Encoding": "identity"})
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        with opener.open(request, timeout=120) as response:
            if response.status == 200:
                # A host may ignore Range and send a complete copy.
                offset = 0
            elif (response.status != 206 or response.headers.get("Content-Range")
                  != f"bytes {offset}-{total - 1}/{total}"):
                raise ValueError(f"Unexpected download range for {final.name}")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != total - offset:
                raise ValueError(f"Unexpected download length for {final.name}")
            with part.open("ab" if offset else "wb") as out:
                while chunk := response.read(4 * 1024 * 1024):
                    if offset + len(chunk) > total:
                        raise ValueError(f"Response exceeded manifest size for {final.name}")
                    out.write(chunk)
                    offset += len(chunk)
            if offset < total:
                raise ValueError(f"Transfer interrupted for {final.name}. Rerun to resume.")
    if not _verified(part, item):
        raise ValueError(f"Digest mismatch. Move aside {part.name} before retrying.")
    # Publish only a verified file and never overwrite an existing target.
    final.hardlink_to(part)
    part.unlink()


def run(profiles, root, download=False):
    entries = {}
    for profile in profiles:
        key = model_check.PROFILES[profile]
        entries.setdefault(key, []).append(profile)
    reports = []
    opener = build_opener(HubRedirect()) if download else None
    for key, aliases in entries.items():
        entry = model_check.CATALOG[key]
        files = entry["files"]
        for item in files:
            _url(entry, item)
        folder = root / ("Qwen3.5-4B" if key == "ranker" else key)
        weights = folder / files[0]["name"] if key == "plus" else folder
        row = dict(profiles=aliases, source=entry["source"], revision=entry["revision"],
                   files=len(files), bytes=sum(item["size"] for item in files),
                   weights=str(weights))
        if download:
            if folder.is_symlink():
                raise ValueError(f"Refusing symbolic link for {key}")
            folder.mkdir(parents=True, exist_ok=True)
            for item in files:
                _fetch(opener, folder, entry, item)
            row["verification"] = model_check.check(aliases[0], weights, full=True)
        reports.append(row)
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", choices=model_check.PROFILES)
    parser.add_argument("--output", required=True, type=Path, help="Checkpoint parent directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Preview only (the default)")
    mode.add_argument("--download", action="store_true", help="Fetch files and check all digests")
    args = parser.parse_args(argv)
    try:
        reports = run(args.profiles, args.output.expanduser(), args.download)
    except (OSError, ValueError, HTTPException) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(mode="download" if args.download else "plan", models=reports), indent=2))


if __name__ == "__main__":
    main()
