"""Download tool (standard library only). Run it on the machine with the CUDA GPU.

1. Whole-file download: multiple connections, resumable, hash checked afterwards.
         python scripts/data/fetch.py get <URL> <dest> [--sha256 X | --sha1 X | --md5 X] [--conns 8]
2. Take only some files out of a remote ZIP (no need to download the whole archive):
         python scripts/data/fetch.py zip-list <URL> [--match substring]
         python scripts/data/fetch.py zip-get <URL> --members list.txt --out dir [--strip 1] [--conns 8]
     The list has one in-ZIP path per line. Every extracted file is checked against the CRC32 stored in the ZIP.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import http.client
import io
import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "python-urllib (generic downloader)"
SEG = 8 * 1024 * 1024


def _open(url: str, start: int | None = None, end: int | None = None, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{'' if end is None else end}")
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_range(url: str, start: int, end: int, tries: int = 12, on_bytes=None) -> bytes:
    """Fetch [start, end] (inclusive). After a dropped or timed-out connection, resume from the received offset instead of starting over."""
    want = end - start + 1
    buf = bytearray()
    fails = 0
    while len(buf) < want:
        got = 0
        try:
            with _open(url, start + len(buf), end) as r:
                if r.status != 206:
                    raise IOError(f"server did not return the requested range (status {r.status})")
                while len(buf) < want:
                    chunk = r.read(min(256 * 1024, want - len(buf)))
                    if not chunk:
                        break
                    buf += chunk
                    got += len(chunk)
                    if on_bytes:
                        on_bytes(len(chunk))
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            pass
        if len(buf) < want:
            fails = 0 if got else fails + 1
            if fails >= tries:
                raise IOError(f"still failing after several retries: {url} [{start}-{end}]")
            time.sleep(min(30, 2 ** fails))
    return bytes(buf)


def remote_size(url: str) -> int:
    for k in range(8):
        try:
            with _open(url, 0, 0) as r:
                return int(r.headers["Content-Range"].rsplit("/", 1)[1])
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            if k == 7:
                raise
            time.sleep(min(30, 2 ** k))
    raise AssertionError


class Progress:
    def __init__(self, total: int, done: int = 0):
        self.total, self.done, self.base = total, done, done
        self.t0 = self.t_print = time.perf_counter()
        self.lock = threading.Lock()

    def add(self, n: int, extra: str = "") -> None:
        with self.lock:
            self.done += n
            now = time.perf_counter()
            if now - self.t_print < 15 and self.done < self.total:
                return
            self.t_print = now
            rate = (self.done - self.base) / max(1e-6, now - self.t0)
            eta = (self.total - self.done) / max(1.0, rate)
            print(f"{self.done / 1e6:.0f} / {self.total / 1e6:.0f} MB  {100 * self.done / max(1, self.total):.1f}%  "
                  f"{rate / 1e6:.2f} MB/s  ETA {eta / 60:.0f} min {extra}", flush=True)


def cmd_get(args) -> None:
    dest = pathlib.Path(args.dest)
    if dest.exists():
        print(f"{dest} already exists, skipping download", flush=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = remote_size(args.url)
        part = dest.with_name(dest.name + ".part")
        state_path = dest.with_name(dest.name + ".part.json")
        done: set[int] = set()
        if part.exists() and state_path.exists():
            st = json.loads(state_path.read_text())
            if st.get("size") == size and st.get("seg") == SEG:
                done = set(st["done"])
        if not part.exists() or not done:
            with open(part, "wb") as f:
                f.truncate(size)
        segs = [k for k in range((size + SEG - 1) // SEG) if k not in done]
        prog = Progress(size, len(done) * SEG)
        lock = threading.Lock()
        fd = os.open(part, os.O_RDWR | getattr(os, "O_BINARY", 0))

        def work(k: int) -> None:
            s, e = k * SEG, min(size, (k + 1) * SEG) - 1
            data = fetch_range(args.url, s, e, on_bytes=prog.add)
            with lock:
                os.lseek(fd, s, os.SEEK_SET)
                os.write(fd, data)
                done.add(k)
                state_path.write_text(json.dumps({"size": size, "seg": SEG, "done": sorted(done)}))

        try:
            with ThreadPoolExecutor(args.conns) as pool:
                for fut in as_completed([pool.submit(work, k) for k in segs]):
                    fut.result()
        finally:
            os.close(fd)
        part.replace(dest)
        state_path.unlink(missing_ok=True)
    for algo in ("sha256", "sha1", "md5"):
        want = getattr(args, algo)
        if want:
            h = hashlib.new(algo)
            with open(dest, "rb") as f:
                for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(block)
            ok = h.hexdigest().lower() == want.lower()
            print(f"{algo} {'matches' if ok else 'MISMATCH!'}: {h.hexdigest()}", flush=True)
            if not ok:
                sys.exit(2)
    print(f"done: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


class RemoteFile(io.RawIOBase):
    """Wrap a remote file as a seekable object so zipfile can read the directory. Block cached."""

    BLOCK = 1024 * 1024

    def __init__(self, url: str):
        self.url, self.size, self.pos = url, remote_size(url), 0
        self.cache: dict[int, bytes] = {}

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        out = bytearray()
        while self.pos < end:
            b = self.pos // self.BLOCK
            if b not in self.cache:
                if len(self.cache) > 16:
                    self.cache.pop(next(iter(self.cache)))
                s = b * self.BLOCK
                self.cache[b] = fetch_range(self.url, s, min(self.size, s + self.BLOCK) - 1)
            blk = self.cache[b]
            o = self.pos - b * self.BLOCK
            take = min(end - self.pos, len(blk) - o)
            out += blk[o:o + take]
            self.pos += take
        return bytes(out)

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


def _zip_index(url: str) -> dict[str, zipfile.ZipInfo]:
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=1024 * 1024)) as z:
        return {i.filename: i for i in z.infolist() if not i.is_dir()}


def cmd_zip_list(args) -> None:
    idx = _zip_index(args.url)
    names = [n for n in idx if (not args.match or args.match in n) and (not args.ends or n.endswith(tuple(args.ends)))]
    total = sum(idx[n].compress_size for n in names)
    for n in names[: args.show]:
        print(f"{idx[n].compress_size:>12}  {n}")
    print(f"{len(names)} files, {total / 1e9:.2f} GB ({len(idx)} files in the ZIP)", flush=True)
    if args.save:
        pathlib.Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.save).write_text("".join(f"{n}\t{idx[n].compress_size}\n" for n in names), encoding="utf-8")


def cmd_zip_get(args) -> None:
    idx = _zip_index(args.url)
    want = [l.split("\t")[0].strip() for l in open(args.members, encoding="utf-8") if l.strip()]
    missing = [n for n in want if n not in idx]
    if missing:
        print(f"{len(missing)} files are not in the ZIP, e.g. {missing[:3]}", flush=True)
    want = [n for n in want if n in idx]
    out = pathlib.Path(args.out)

    def target(name: str) -> pathlib.Path:
        parts = pathlib.PurePosixPath(name).parts[args.strip:]
        if not parts or any(p in ("..", "") or ":" in p for p in parts):
            raise ValueError(f"unsafe path: {name}")
        return out.joinpath(*parts)

    size = remote_size(args.url)
    todo = [n for n in want if not (target(n).exists() and target(n).stat().st_size == idx[n].file_size)]
    total = sum(idx[n].compress_size for n in todo)
    print(f"{len(want)} files needed, {len(want) - len(todo)} present, {len(todo)} to download / {total / 1e9:.2f} GB", flush=True)
    prog = Progress(total)
    failed: list[str] = []

    def work(name: str) -> None:
        info = idx[name]
        # the local header length is only known after reading it, so fetch 512 extra bytes and get it all at once
        raw = fetch_range(args.url, info.header_offset, min(size, info.header_offset + 30 + 512 + info.compress_size) - 1)
        if raw[:4] != b"PK\x03\x04":
            raise IOError("not a ZIP local file header")
        off = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
        body = raw[off:off + info.compress_size]
        if len(body) != info.compress_size:
            body = fetch_range(args.url, info.header_offset + off, info.header_offset + off + info.compress_size - 1)
        if info.compress_type == zipfile.ZIP_DEFLATED:
            body = zlib.decompress(body, -15)
        elif info.compress_type == zipfile.ZIP_BZIP2:
            body = bz2.decompress(body)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise IOError(f"unsupported compression method {info.compress_type}")
        if zlib.crc32(body) != info.CRC or len(body) != info.file_size:
            raise IOError("CRC check failed")
        dst = target(name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        tmp.write_bytes(body)
        tmp.replace(dst)
        prog.add(info.compress_size)

    with ThreadPoolExecutor(args.conns) as pool:
        futs = {pool.submit(work, n): n for n in todo}
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as ex:
                failed.append(futs[fut])
                print(f"failed {futs[fut]}: {type(ex).__name__}: {ex}", flush=True)
    print(f"done: {len(todo) - len(failed)} succeeded, {len(failed)} failed (rerun this command to fetch only the failed ones)", flush=True)
    if failed:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get")
    g.add_argument("url")
    g.add_argument("dest")
    g.add_argument("--sha256", default="")
    g.add_argument("--sha1", default="")
    g.add_argument("--md5", default="")
    g.add_argument("--conns", type=int, default=8)
    g.set_defaults(fn=cmd_get)
    l = sub.add_parser("zip-list")
    l.add_argument("url")
    l.add_argument("--match", default="")
    l.add_argument("--ends", nargs="*", default=[], help="only files ending with these suffixes")
    l.add_argument("--show", type=int, default=10)
    l.add_argument("--save", default="")
    l.set_defaults(fn=cmd_zip_list)
    z = sub.add_parser("zip-get")
    z.add_argument("url")
    z.add_argument("--members", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--strip", type=int, default=0, help="strip this many leading directories from in-ZIP paths")
    z.add_argument("--conns", type=int, default=8)
    z.set_defaults(fn=cmd_zip_get)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
