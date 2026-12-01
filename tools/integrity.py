#!/usr/bin/env python3
"""Checks every file a run reads against its true content and repairs what does not match.

The Orin SD card returned map files and TensorRT engines whose bytes differ from what was written, while the copies in
the page cache were still right. Every hash here is taken from the card itself (the page cache of the file is dropped
first), so a file that passes is what the card really holds.

  python tools/integrity.py tree [--fix]          the git object store (git fsck) and the files tracked by git against the commit
  python tools/integrity.py hf                    blobs of the public MASt3R checkpoint in the Hugging Face cache (and of
                                                  this folder's own cache) against their names, report only
  python tools/integrity.py maps STEM [STEM ...]  map tars of the HF map dataset (maps/STEM.tar, glob allowed):
                                                  fetched, checked against the sha256 of the dataset, extracted, and
                                                  every extracted file checked on the card; files that still match
                                                  their record are kept
  python tools/integrity.py files PATH [PATH ...] the given extracted map files against their record, their tar
                                                  fetched again when one differs
"""
import argparse
import fnmatch
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get("MAPS_REPO", "mskweon/swimm3r-loc-maps")
MANIFEST = os.path.join(D, ".cache", "maps", "manifest.json")
CHUNK = 8 << 20
REGENERATED = {"all.txt", "frames.txt", "split.json", "frames_every.txt"}
WARM = os.environ.get("INTEGRITY_WARM", "0") == "1"
SRC = "memory (page cache kept, INTEGRITY_WARM=1)" if WARM else "the card"
MAPS_HF_HOME = os.environ.get("HF_HOME") or os.path.join(D, ".cache", "hf")


def maps_token():
    p = os.path.join(MAPS_HF_HOME, "token")
    if os.path.isfile(p):
        with open(p) as f:
            return f.read().strip() or None
    return None


def drop_cache(path):
    if WARM:
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass
    finally:
        os.close(fd)


def hash_file(path, git_blob=False, cold=True):
    if cold:
        drop_cache(path)
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_checked(path, data, tries=3):
    want = hashlib.sha256(data).hexdigest()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for k in range(tries):
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        if hash_file(path) == want:
            return want
        print("[integrity] %s read back from the card differs from what was written (try %d of %d)" % (path, k + 1, tries), flush=True)
        time.sleep(1.0)
    raise RuntimeError("the card does not keep %s: after %d writes the bytes read back still differ" % (path, tries))


def load_manifest():
    try:
        with open(MANIFEST) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_manifest(m):
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    tmp = MANIFEST + ".part"
    with open(tmp, "w") as f:
        json.dump(m, f, indent=0, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, MANIFEST)


def git(*args, repo=None):
    return subprocess.run(["git", "-C", repo or D] + list(args), capture_output=True)


def cmd_tree(fix, repo=None):
    repo = os.path.abspath(repo or D)
    pk = os.path.join(repo, ".git", "objects", "pack")
    if os.path.isdir(pk):
        for f in os.listdir(pk):
            drop_cache(os.path.join(pk, f))
    fs = git("fsck", "--full", "--no-dangling", repo=repo)
    if fs.returncode != 0:
        print("[integrity] the git object store on the card is damaged (git fsck: %s): clone the branch anew next to this folder, see the instructions of the run" % (
            (fs.stderr or fs.stdout).decode(errors="replace").strip().splitlines() or ["no output"])[-1][:200], flush=True)
        return 1
    r = git("ls-tree", "-r", "-z", "HEAD", repo=repo)
    if r.returncode != 0:
        print("[integrity] git ls-tree failed: %s" % r.stderr.decode()[:300], flush=True)
        return 1
    files = []
    for rec in r.stdout.split(b"\0"):
        if not rec:
            continue
        meta, p = rec.split(b"\t", 1)
        mode, typ, oid = meta.split()
        if typ == b"blob" and mode in (b"100644", b"100755"):
            files.append((p.decode(), oid.decode()))
    a = time.time()
    bad, size = [], 0
    for p, oid in files:
        fp = os.path.join(repo, p)
        if not os.path.isfile(fp):
            bad.append(p)
            continue
        size += os.path.getsize(fp)
        if hash_file(fp, git_blob=True) != oid:
            bad.append(p)
    print(("[integrity] tree %s: %d tracked files, %.0f MB read from " + SRC + " in %.0f s, %d differ from the commit%s") % (
        os.path.relpath(repo, D) if repo != D else ".", len(files), size / 1e6, time.time() - a, len(bad), (": " + ", ".join(bad[:8]) + (" ..." if len(bad) > 8 else "")) if bad else ""), flush=True)
    if not bad or not fix:
        return 1 if bad else 0
    want = dict(files)
    for p in bad:
        fp = os.path.join(repo, p)
        r = git("cat-file", "blob", want[p], repo=repo)
        if r.returncode != 0 or hashlib.sha1(b"blob %d\0" % len(r.stdout) + r.stdout).hexdigest() != want[p]:
            print("[integrity] %s: the git object store on the card is damaged too, fetch the branch again (git fetch --depth 1 --refetch origin orin)" % p, flush=True)
            continue
        try:
            write_checked(fp, r.stdout)
            print("[integrity] %s restored from the commit" % p, flush=True)
        except RuntimeError as e:
            print("[integrity] %s" % e, flush=True)
    left = [p for p in bad if not os.path.isfile(os.path.join(repo, p)) or hash_file(os.path.join(repo, p), git_blob=True) != want[p]]
    print("[integrity] tree after repair: %d files still differ%s" % (len(left), (": " + ", ".join(left[:8])) if left else ""), flush=True)
    return 1 if left else 0


def hf_roots():
    roots = []
    try:
        from huggingface_hub import constants
        roots.append(constants.HF_HUB_CACHE)
    except Exception:
        pass
    roots.append(os.path.join(D, ".cache", "hf", "hub"))
    out = []
    for r in roots:
        r = os.path.realpath(r)
        if os.path.isdir(r) and r not in out:
            out.append(r)
    return out


USED_REPOS = {"models--naver--MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"}


def cmd_hf():
    nbad, n = 0, 0
    own = os.path.realpath(D) + os.sep
    for root in hf_roots():
        for repo in sorted(os.listdir(root)):
            if not (root + os.sep).startswith(own) and repo not in USED_REPOS:
                continue
            bd = os.path.join(root, repo, "blobs")
            if not os.path.isdir(bd):
                continue
            for name in sorted(os.listdir(bd)):
                fp = os.path.join(bd, name)
                if not os.path.isfile(fp) or name.endswith(".incomplete") or name.endswith(".lock"):
                    continue
                if len(name) == 64:
                    ok = hash_file(fp) == name
                elif len(name) == 40:
                    ok = hash_file(fp, git_blob=True) == name
                else:
                    continue
                n += 1
                if not ok:
                    nbad += 1
                    inside = os.path.realpath(fp).startswith(os.path.realpath(D) + os.sep)
                    print("[integrity] hf: %s/%s differs from its name, %s" % (repo, name[:12], "delete it and run again to fetch it anew" if inside else
                          "outside this folder, left alone: ask whoever owns that cache"), flush=True)
    print("[integrity] hf: %d blobs checked, %d differ" % (n, nbad), flush=True)
    return 1 if nbad else 0


def remote_tars(patterns):
    from huggingface_hub import HfApi
    api = HfApi(token=maps_token())
    out = {}
    for f in api.list_repo_tree(REPO, path_in_repo="maps", repo_type="dataset"):
        name = getattr(f, "path", "")
        if not name.endswith(".tar"):
            continue
        stem = os.path.basename(name)[:-4]
        if any(fnmatch.fnmatch(stem, p) for p in patterns):
            lfs = getattr(f, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs is not None else None
            if sha is None and isinstance(lfs, dict):
                sha = lfs.get("sha256")
            out[stem] = dict(path=name, sha256=sha, size=getattr(f, "size", None))
    return out


def download(path, no_xet):
    code = ("import sys\nfrom huggingface_hub import hf_hub_download\n"
            "print(hf_hub_download(sys.argv[1], sys.argv[2], repo_type='dataset', local_dir=sys.argv[3], force_download=True))\n")
    dst = os.path.join(D, ".cache", "maps", path)
    env = dict(os.environ)
    env["HF_HOME"] = MAPS_HF_HOME
    tok = maps_token()
    if tok:
        env["HF_TOKEN"] = tok
    if no_xet:
        env["HF_HUB_DISABLE_XET"] = "1"
    limit = float(os.environ.get("MAPS_DOWNLOAD_TIMEOUT", "1800"))
    try:
        r = subprocess.run([sys.executable, "-c", code, REPO, path, os.path.join(D, ".cache", "maps")], env=env, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        if os.path.isfile(dst):
            print("[integrity] the download of %s did not end within %.0f s, the file it wrote is checked instead" % (path, limit), flush=True)
            return dst
        raise RuntimeError("download of %s did not end within %.0f s and wrote no file" % (path, limit))
    if r.returncode != 0:
        raise RuntimeError("download of %s failed: %s" % (path, (r.stderr or r.stdout).strip().splitlines()[-1][:300] if (r.stderr or r.stdout).strip() else "no output"))
    return r.stdout.strip().splitlines()[-1]


def fetch_tar(stem, info, tries=3):
    have = os.path.join(D, ".cache", "maps", info["path"])
    if info["sha256"] and os.path.isfile(have) and os.path.getsize(have) == info["size"]:
        with open(have, "rb") as f:
            data = f.read()
        sha = hashlib.sha256(data).hexdigest()
        if sha == info["sha256"]:
            os.remove(have)
            print("[integrity] %s: the tar already here matches the dataset, used without a new download" % stem, flush=True)
            return data, sha
        del data
    for k in range(tries):
        no_xet = k > 0 or os.environ.get("MAPS_NO_XET", "0") == "1"
        if no_xet:
            xc = os.path.realpath(os.path.join(MAPS_HF_HOME, "xet"))
            if os.path.isdir(xc) and xc.startswith(os.path.realpath(D) + os.sep):
                shutil.rmtree(xc, ignore_errors=True)
        p = download(info["path"], no_xet)
        drop_cache(p)
        with open(p, "rb") as f:
            data = f.read()
        os.remove(p)
        sha = hashlib.sha256(data).hexdigest()
        if info["sha256"] is None or sha == info["sha256"]:
            return data, sha
        print("[integrity] %s: downloaded bytes differ from the dataset (sha256 %s, expected %s), try %d of %d%s" % (
            stem, sha[:12], info["sha256"][:12], k + 1, tries, ", next try without the xet chunk cache" if k + 1 < tries else ""), flush=True)
    raise RuntimeError("%s: %d downloads all differ from the dataset" % (stem, tries))


def extract(stem, data, sha, man):
    keep = {k: v for k, v in man.items() if v.get("tar") != stem}
    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            rel = os.path.normpath(m.name)
            if os.path.isabs(rel) or rel.startswith(".."):
                raise RuntimeError("%s: member %s points outside the folder" % (stem, m.name))
            b = tf.extractfile(m).read()
            keep[rel] = dict(sha256=write_checked(os.path.join(D, rel), b), size=len(b), tar=stem, tar_sha256=sha, tar_size=len(data))
            n += 1
    man.clear()
    man.update(keep)
    save_manifest(man)
    return n


def verify(rels, man):
    bad = []
    for rel in rels:
        if os.path.basename(rel) in REGENERATED:
            continue
        rec = man.get(rel)
        fp = os.path.join(D, rel)
        if rec is None or not os.path.isfile(fp) or os.path.getsize(fp) != rec["size"] or hash_file(fp) != rec["sha256"]:
            bad.append(rel)
    return bad


def ensure(stems_or_patterns, man=None):
    man = load_manifest() if man is None else man
    remote = remote_tars(stems_or_patterns)
    missing = [p for p in stems_or_patterns if not any(fnmatch.fnmatch(s, p) for s in remote)]
    if missing:
        print("[integrity] maps: no tar in %s matches %s" % (REPO, ", ".join(missing)), flush=True)
    rc = 1 if missing else 0
    for stem in sorted(remote):
        info = remote[stem]
        rels = [k for k, v in man.items() if v.get("tar") == stem]
        flagged = [r for r in rels if man[r].get("bad")]
        if info["sha256"] is not None:
            same = bool(rels) and all(man[r].get("tar_sha256") == info["sha256"] for r in rels)
        else:
            same = bool(rels) and all(man[r].get("tar_sha256") and man[r].get("tar_size") == info["size"] for r in rels)
        if flagged:
            print("[integrity] maps: %s has %d files that differ from their record (%s), fetched again" % (stem, len(flagged), ", ".join(flagged[:4])), flush=True)
        elif same:
            bad = verify(rels, man)
            if not bad:
                print("[integrity] maps: %s ok (%d files checked in %s)" % (stem, len(rels), SRC), flush=True)
                continue
            print("[integrity] maps: %s has %d files that differ from their record (%s), fetched again" % (stem, len(bad), ", ".join(bad[:4])), flush=True)
        else:
            print("[integrity] maps: %s %s, fetched" % (stem, "has no record yet" if not rels else "changed in the dataset"), flush=True)
        try:
            data, sha = fetch_tar(stem, info)
            n = extract(stem, data, sha, man)
            print(("[integrity] maps: %s ready, %d files written and read back from " + SRC + "%s") % (
                stem, n, "" if info["sha256"] else " (the dataset lists no sha256 for this tar, only the read back is checked)"), flush=True)
        except Exception as e:
            print("[integrity] maps: %s not ready: %s" % (stem, str(e)[:300]), flush=True)
            rc = 1
    return rc


def cmd_files(paths):
    man = load_manifest()
    rels, unknown = [], []
    for p in paths:
        r = os.path.normpath(os.path.relpath(os.path.abspath(p), D))
        under = sorted(k for k in man if k.startswith(r + os.sep) and os.path.basename(k) not in REGENERATED)
        if r in man:
            rels.append(r)
        elif under:
            rels += under
        elif os.path.isdir(os.path.join(D, r)) or os.path.basename(r) in REGENERATED:
            continue
        else:
            unknown.append(r)
    if unknown:
        print("[integrity] files missing or without a record (fetched by an older script): %s, run the maps command for their tar" % ", ".join(unknown[:6]), flush=True)
    bad = verify(rels, man)
    if not bad:
        print("[integrity] files: %d checked in %s, all match" % (len(rels), SRC), flush=True)
        return 1 if unknown else 0
    stems = sorted({man[r]["tar"] for r in bad})
    print("[integrity] files: %d differ (%s), their tars fetched again: %s" % (len(bad), ", ".join(bad[:4]), ", ".join(stems)), flush=True)
    for r in bad:
        man[r]["bad"] = True
    return ensure(stems, man) or (1 if unknown else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tree")
    t.add_argument("--fix", action="store_true")
    t.add_argument("--repo", default=None)
    sub.add_parser("hf")
    m = sub.add_parser("maps")
    m.add_argument("stems", nargs="+")
    f = sub.add_parser("files")
    f.add_argument("paths", nargs="+")
    a = ap.parse_args()
    os.chdir(D)
    if a.cmd == "tree":
        return cmd_tree(a.fix, a.repo)
    if a.cmd == "hf":
        return cmd_hf()
    if a.cmd == "maps":
        return ensure(a.stems)
    return cmd_files(a.paths)


if __name__ == "__main__":
    sys.exit(main())
