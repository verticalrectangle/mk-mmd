"""The recorded cases the repository keeps: a recorder (tests/blender/*_cases.py, tests/clip_cases.py) writes more than
the tests need; this keeps, per family, the files and the part of each named below, and gzips them (`NAME.json.gz`,
no timestamp: the same recording gives the same bytes; the tests read them through tests/common/mod.rs).

    python mkr/mkr-rig/tests/trim_cases.py FAMILY ...      (after the family's recorder; no argument: every family)

A file matched by none of its family's patterns is deleted. What a pattern keeps:
- `rows` N: a bit-exact file's first N rows (each column cut there; a row's parent comes before it);
- `cases` N: of a `{"cases": [...]}` file, the first case of each kind (its name without the trailing numbers), then
  the next ones up to N in all: no kind of case is dropped;
- `frames` N: every case's `frames` and `values` (and, in a mesh cache case, the frames' list) at N frames spread
  over its range, the first and the last among them;
- a list's key (or `lists`: every top-level list, or `items` when the file is a list) N: N entries spread over it.
Files a reader in `src/` takes (scene files, mesh dumps, point caches) stay as they are, but for the scene files of the
families in COMPACT, written again without indentation.
"""
import gzip
import json
import os
import re
import sys

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# family: [(file name pattern (the name without .json), what, how many)]; None: kept whole
KEEP = {
    "anim": [(r"\w+_expect", None, 0)],
    "bone": [(r"bits_.*_0", "rows", 40), (r"rig_0", "poses", 2)],
    # con_copy's _0 near the origin, _1 (cl_bench: 2) 400 m out; the other families' further files are more seeds
    "con_copy": [(r"bits_(ct|cr|tr)_(bench\d?|modes)_[01]", "rows", 25), (r"bits_cl_bench_[02]", "rows", 25),
                 (r"bits_cl_(bones|modes)_[01]", "rows", 25), (r"(copy_\w+|transformation\w*|bones)", "cases", 24)],
    "con_more": [(r"survey|edges", None, 0), (r"\w+", "cases", 30)],
    "con_track": [(r"bits_.*_0", "rows", 40), (r"(?!bits_)\w+", "cases", 30)],
    "conspace": [(r"bits_(far|near|scaled)_0", "rows", 15), (r"convert_\w+", "conversions", 60),
                 (r"blend|objects|owner_orient", None, 0)],
    "clip": [(r"walk|walk_meshes", None, 0), (r"\w+", "lists", 4)],
    "curve": [(r"curves_1_\d+", None, 0)],
    "curvemesh": [(r"\w+", "cases", 3)],
    "fcurve": [(r"\w+", "cases", 12)],
    "follow_path": [(r"\w+", "cases", 10)],
    # long2: the one long curve kept (1500 keys of mixed values); the int and fractional ones are build's kinds
    "handles": [(r"long2_0", None, 0), (r"(?!long)\w+_0", "cases", 24), (r"(none|accel)_1", "cases", 12)],
    "held": [(r"\w+", "cases", 20)],
    "ik": [(r"synthetic_\w+", None, 0)],
    "meshcache": [(r"case_\w+", "frames", 3)],
    # quat_<influence tenths>: 7 kept (a partial blend: 3 and 10 the same paths)
    "nla": [(r"(?!quat_(3|10)$)\w+", "frames", 6)],
    "object": [(r"bits_.*_0", "rows", 40), (r"place_\w+_0", "rows", 20), (r"hierarchy|bones|cameras", None, 0)],
    "ribbonmesh": [(r"tree_\w+_0a", "cases", 2), (r"trim", "cases", 30), (r"resample", "cases", 16),
                   (r"frames|subdivide", "cases", 6), (r"sweep", "cases", 4)],
    "shapes": [(r"drivers_1_\d+", "drivers", 30), (r"shape_keys", None, 0)],
    "skin": [(r"bvh_\w+", None, 0), (r"case_\w+", "items", 2)],
    "values": [(r"\w+_expect", None, 0)],
}
# Families whose kept files go into one `cases.gz` in their folder ({name: the file's text}, gzipped): one file for
# many small ones; the pattern (or None) names the files left out of it, which other readers (tests/*.py) take alone.
BUNDLE = {"bone": None, "clip": None, "con_copy": None, "con_more": None, "con_track": None, "conspace": None,
          "curve": None, "curvemesh": None, "follow_path": None, "ik": None, "meshcache": None, "nla": None,
          "object": r"place_\w+", "ribbonmesh": None, "shapes": None, "skin": r"bvh_\w+"}
# Families whose scene files (`scene.json`, read by `src/`'s reader) are kept without the dump's indentation.
COMPACT = ["anim", "eval", "values"]


def spread(xs, n):
    """`n` entries of `xs` evenly spread, its first and last among them."""
    if len(xs) <= n:
        return xs
    if n == 1:
        return xs[:1]
    return [xs[round(i * (len(xs) - 1) / (n - 1))] for i in range(n)]


def rows_of(d):
    if isinstance(d.get("n"), int):
        return d["n"]
    if "nint" in d:
        return len(d["ints"]) // d["nint"]
    for k in ("parent", "mode"):
        if isinstance(d.get(k), list):
            return len(d[k])
    raise ValueError(f"no row count among {list(d)}")


def cut_rows(d, n_keep):
    """A bit-exact file's first `n_keep` rows: each list and each hex string whose length is a whole number of entries
    a row is cut there; the rest (one-off matrices, settings) stays."""
    n = rows_of(d)
    if n_keep >= n:
        return d
    out = {}
    for k, v in d.items():
        if isinstance(v, list) and len(v) % n == 0:
            out[k] = v[:len(v) // n * n_keep]
        elif isinstance(v, str) and len(v) % n == 0 and len(v) // n % 8 == 0:
            out[k] = v[:len(v) // n * n_keep]
        elif isinstance(v, dict) and v and all(isinstance(x, list) and len(x) == n for x in v.values()):
            out[k] = {kk: x[:n_keep] for kk, x in v.items()}
        else:
            out[k] = v
    if isinstance(out.get("n"), int):
        out["n"] = n_keep
    return out


def kind(name):
    return re.sub(r"(_?\d+(\.\d+)?)+$", "", re.sub(r"_\d+_", "_", str(name)))


def cut_cases(cases, n):
    first, seen = set(), set()
    for i, c in enumerate(cases):
        k = kind(c.get("name", i))
        if k not in seen:
            seen.add(k)
            first.add(i)
    rest = [i for i in range(len(cases)) if i not in first][:max(n - len(first), 0)]
    return [cases[i] for i in sorted(first | set(rest))]


def cut_frames(case, n):
    if "values" in case:
        idx = spread(list(range(len(case["frames"]))), n)
        return dict(case, frames=[case["frames"][i] for i in idx], values=[case["values"][i] for i in idx])
    return dict(case, frames=spread(case["frames"], n))


def cut(d, what, count):
    if what is None:
        return d
    if what == "rows":
        return cut_rows(d, count)
    if what == "cases":
        return dict(d, cases=cut_cases(d["cases"], count))
    if what == "frames":
        return dict(d, cases=[cut_frames(c, count) for c in d["cases"]]) if "cases" in d else cut_frames(d, count)
    if what == "items":
        return spread(d, count)
    if what == "lists":
        return {k: spread(v, count) if isinstance(v, list) else v for k, v in d.items()}
    return dict(d, **{what: spread(d[what], count)})


def compact(folder):
    for root, _, files in os.walk(folder):
        if "scene.json" in files:
            path = os.path.join(root, "scene.json")
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(d, fh, separators=(",", ":"), ensure_ascii=False)


def trim(family):
    folder = os.path.join(DATA, family)
    if family in COMPACT:
        compact(folder)
    rules = KEEP.get(family, [])
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        stem, path = name[:-5], os.path.join(folder, name)
        rule = next((r for r in rules if re.fullmatch(r[0], stem)), None)
        if rule is None:
            os.remove(path)
            continue
        with open(path) as fh:
            d = cut(json.load(fh), rule[1], rule[2])
        with gzip.GzipFile(path + ".gz", "wb", 9, mtime=0) as fh:
            fh.write(json.dumps(d, separators=(",", ":")).encode())
        os.remove(path)
    for name in os.listdir(folder):
        if name.endswith(".json.gz") and not any(re.fullmatch(r[0], name[:-8]) for r in rules):
            os.remove(os.path.join(folder, name))
    if family in BUNDLE:
        bundle(folder, rules, BUNDLE[family])


def bundle(folder, rules, alone):
    path = os.path.join(folder, "cases.gz")
    members = {}
    if os.path.exists(path):
        with gzip.open(path, "rt") as fh:
            members = json.load(fh)
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json.gz") and not (alone and re.fullmatch(alone, name[:-8])):
            with gzip.open(os.path.join(folder, name), "rt") as fh:
                members[name[:-8]] = fh.read()
            os.remove(os.path.join(folder, name))
    members = {k: v for k, v in sorted(members.items()) if any(re.fullmatch(r[0], k) for r in rules)}
    with gzip.GzipFile(path, "wb", 9, mtime=0) as fh:
        fh.write(json.dumps(members, separators=(",", ":")).encode())


if __name__ == "__main__":
    for fam in sys.argv[1:] or sorted(set(KEEP) | set(COMPACT)):
        trim(fam)
