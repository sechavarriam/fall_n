# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Census of `if constexpr` branch choices, to check that a rename batch changes no behavior.

A rename can make a `requires` probe or a concept false without any compile error, and the
program then takes the other branch. This tool counts, for every `if constexpr` in the tree,
how many template instantiations take each value. A pure rename leaves every count unchanged.

How it works. `record` extracts a commit with `git archive`, wraps each `if constexpr`
condition as

    if constexpr (::fall_n_census_probe<(cond), FILE, LINE, ORD, decltype([] {})>())

without adding lines, and parses every translation unit with Clang. The lambda type is
distinct in each instantiation, so each instantiation yields its own specialization of the
probe, which `-ast-dump-filter=fall_n_census_probe` lists with its arguments.

The compile database comes from the preset that drops the precompiled header (Clang cannot
read GCC's). With --configure the tool configures the extracted commit itself, so the
database lists exactly the units of that commit; without it, configure the working tree
first (cmake --preset tooling) and the tool reads build-tooling/compile_commands.json.

  py -3.12 tools/naming/census.py record COMMIT --out census.tsv [--configure] [--jobs N] [file ...]
  py -3.12 tools/naming/census.py compare before.tsv after.tsv [--git BASE HEAD]

Rows of the census: file, line, ordinal of the `if constexpr` on that line, value, number of
instantiations. `compare` carries the lines of BASE to HEAD one first-parent commit at a
time through `git diff -M -U0`, so commits that rename tokens in place, add namespace lines
or move files compare row by row. A line the diff cannot carry (its file was joined into
another, or its hunk changed the line count) is looked up by content: a window of at least
three lines around it must appear exactly once among the files the commit wrote.
"""
import argparse
import collections
import concurrent.futures
import io
import json
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

GCC_ONLY = ("-fconcepts-diagnostics-depth", "-Wa,", "-fno-semantic-interposition",
            "-fdiagnostics-color", "-Wno-error=maybe-uninitialized", "-fno-fat-lto",
            "-flto", "-Wno-maybe-uninitialized", "-fmax-errors", "-Werror")
SOURCE = re.compile(r"\.(hh|hpp|h|cpp|cc|cxx)$")
SKIP = ("tests/support/doctest.h",)
# Units of the compile checks (fall_n_compile_fail), which must not compile.
SKIP_UNITS = re.compile(r"(^|/)tests/[^/]+/rejects/")
PROBE = ("template <bool V, int F, int L, int O, class U>\n"
         "consteval bool fall_n_census_probe() { return V; }\n")


def scan_if_constexpr(text):
    """Yields (start, end) of each `if constexpr` condition, parentheses included.

    Skips comments, string and character literals and raw strings.
    """
    i, n = 0, len(text)
    word = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "/" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c == "R" and text.startswith('R"', i) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            m = re.match(r'R"([^(\s]*)\(', text[i:])
            if m:
                end = text.find(")" + m.group(1) + '"', i)
                i = n if end < 0 else end + len(m.group(1)) + 2
                continue
        if c in "\"'":
            if c == "'" and i > 0 and text[i - 1].isalnum():  # digit separator 1'000
                i += 1
                continue
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == "i":
            m = word.match(text, i)
            if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                start = m.end() - 1
                end = matching_paren(text, start)
                if end is not None:
                    yield start, end
                    i = start + 1
                    continue
        i += 1


def matching_paren(text, start):
    depth, i, n = 0, start, len(text)
    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            i = text.find("\n", i)
            if i < 0:
                return None
            continue
        if c == "/" and text.startswith("/*", i):
            i = text.find("*/", i + 2) + 2
            continue
        if c in "\"'":
            if c == "'" and i > 0 and text[i - 1].isalnum():
                i += 1
                continue
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def top_level_semicolon(cond):
    depth, last = 0, -1
    for k, c in enumerate(cond):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ";" and depth == 0:
            last = k
    return last


def instrument(root, files):
    """Rewrites the conditions in place. Returns {index: path} and the skipped sites."""
    index, skipped = {}, []
    for fid, rel in enumerate(files):
        p = root / rel
        text = p.read_bytes().decode("utf-8", errors="surrogateescape")
        sites = list(scan_if_constexpr(text))
        if not sites:
            continue
        index[fid] = rel
        out, last, per_line = [], 0, collections.Counter()
        for start, end in sites:
            line = text.count("\n", 0, start) + 1
            ordinal = per_line[line]
            per_line[line] += 1
            cond = text[start + 1:end]
            semi = top_level_semicolon(cond)
            head, tail = (cond[:semi + 1], cond[semi + 1:]) if semi >= 0 else ("", cond)
            if re.match(r"\s*(constexpr|auto|const|bool|int|std::)\b", tail) and "=" in tail:
                skipped.append(f"{rel}:{line}")
                continue
            out.append(text[last:start + 1])
            out.append(f"{head}::fall_n_census_probe<({tail}), {fid}, {line}, {ordinal}, "
                       f"decltype([] {{}})>()")
            last = end
        out.append(text[last:])
        p.write_bytes("".join(out).encode("utf-8", errors="surrogateescape"))
    return index, skipped


def extract(repo, commit, dest):
    data = subprocess.run(["git", "-C", repo, "archive", "--format=tar", commit],
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")


def clang_command(entry, real_root, copy_root, probe, gcc_include):
    args = entry.get("arguments") or shlex.split(entry["command"], posix=False)
    build = str(pathlib.Path(entry["directory"])).replace("\\", "/")

    def move(a):
        b = a.replace("\\", "/")
        if b.lower().find(build.lower()) >= 0:
            return a
        k = b.lower().find(real_root.lower())
        return b[:k] + copy_root + b[k + len(real_root):] if k >= 0 else a

    out, skip = ["clang++"], False
    for a in args[1:]:
        if skip:
            skip = False
            continue
        if a == "-o":
            skip = True
            continue
        if a == "-c" or a.startswith(GCC_ONLY):
            continue
        a = a.replace('\\"', '"')
        if a.startswith('"') and a.endswith('"'):
            a = a[1:-1]
        out.append(move(a))
    return out + ["-fsyntax-only", "-ferror-limit=0", "-Wno-everything",
                  "-include", probe, "-Xclang", "-ast-dump",
                  "-Xclang", "-ast-dump-filter=fall_n_census_probe",
                  "-idirafter", gcc_include]


SPEC = re.compile(r"FunctionDecl (0x[0-9a-f]+) .* used consteval fall_n_census_probe .*implicit_instantiation")
ARG = re.compile(r"TemplateArgument integral '([^']*)'")


def record_one(entry, real_root, copy_root, probe, gcc_include):
    cmd = clang_command(entry, real_root, copy_root, probe, gcc_include)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=entry["directory"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    rows, seen, cur, args = collections.Counter(), set(), None, []
    for line in p.stdout.splitlines():
        m = SPEC.search(line)
        if m:
            cur = m.group(1) if m.group(1) not in seen else None
            args = []
            continue
        if cur:
            a = ARG.search(line)
            if a:
                args.append(a.group(1))
                if len(args) == 4:
                    v, f, ln, o = args
                    rows[(int(f), int(ln), int(o), 1 if v == "true" else 0)] += 1
                    seen.add(cur)
                    cur = None
    errors = [l for l in p.stderr.splitlines() if " error: " in l or "fatal error" in l]
    return entry["file"], p.returncode, errors, rows, time.time() - t0


def configure(copy):
    """Configures the extracted commit with the tooling preset; returns its compile database.

    The database then lists exactly the units of that commit, with the paths of the copy.
    """
    p = subprocess.run(["cmake", "-S", str(copy), "--preset", "tooling"], cwd=copy,
                       capture_output=True, text=True)
    db = copy / "build-tooling" / "compile_commands.json"
    if p.returncode != 0 or not db.is_file():
        sys.exit("configure failed:\n" + (p.stdout + p.stderr)[-2000:])
    return json.load(open(db, encoding="utf-8"))


def cmd_record(a):
    real_root = str(pathlib.Path(a.root).resolve()).replace("\\", "/")
    gcc_include = subprocess.run(["g++", "-print-file-name=include"], capture_output=True,
                                 text=True).stdout.strip()
    work = pathlib.Path(tempfile.mkdtemp(prefix="census-", dir=a.scratch)).resolve()
    copy = work / "tree"
    extract(real_root, a.commit, copy)
    files = sorted(str(p.relative_to(copy)).replace("\\", "/") for p in copy.rglob("*")
                   if p.is_file() and SOURCE.search(p.name)
                   and str(p.relative_to(copy)).replace("\\", "/") not in SKIP)
    copy_root = str(copy).replace("\\", "/")
    if a.configure:
        db, real_root = configure(copy), copy_root
    else:
        db = json.load(open(a.db, encoding="utf-8"))
    db = [e for e in db if not SKIP_UNITS.search(e["file"].replace("\\", "/"))]
    if a.files:
        want = [w.replace("\\", "/") for w in a.files]
        db = [e for e in db if any(e["file"].replace("\\", "/").endswith(w) for w in want)]
    index, skipped = instrument(copy, files)
    probe = work / "census_probe.hh"
    probe.write_text(PROBE, encoding="utf-8")
    total, failed, t0 = collections.Counter(), [], time.time()
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        futs = [pool.submit(record_one, e, real_root, copy_root, str(probe), gcc_include)
                for e in db]
        for fut in concurrent.futures.as_completed(futs):
            f, rc, errors, rows, secs = fut.result()
            total.update(rows)
            name = f.replace("\\", "/")[len(real_root):].lstrip("/")
            if rc != 0 or a.verbose:
                print(f"{name}: rc={rc} seconds={secs:.0f} rows={len(rows)} "
                      f"errors={len(errors)}", flush=True)
                for l in errors[:3]:
                    print("   " + l.replace(copy_root, "<copy>")[:240])
            if rc != 0:
                failed.append(name)
    with open(a.out, "w", encoding="utf-8", newline="\n") as out:
        out.write(f"# commit {a.commit} units {len(db)} failed {len(failed)} "
                  f"skipped {len(skipped)}\n")
        out.write("file\tline\tordinal\tvalue\tcount\n")
        for (f, ln, o, v) in sorted(total, key=lambda k: (index[k[0]], k[1], k[2], k[3])):
            out.write(f"{index[f]}\t{ln}\t{o}\t{v}\t{total[(f, ln, o, v)]}\n")
    sites = {(f, ln, o) for f, ln, o, _ in total}
    print(f"commit {a.commit}: units {len(db)}, failed {len(failed)}, "
          f"instrumented files {len(index)}, sites seen {len(sites)}, "
          f"instantiations {sum(total.values())}, skipped sites {len(skipped)}, "
          f"minutes {(time.time() - t0) / 60:.1f} -> {a.out}")
    for s in skipped:
        print("  skipped " + s)
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if failed else 0


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.startswith("file\t"):
                continue
            file, ln, o, v, n = line.rstrip("\n").split("\t")
            rows[(file, int(ln), int(o), int(v))] = int(n)
    return rows


def line_map(root, base, head):
    """Carries (file, line) of BASE to HEAD through the zero-context diff."""
    out = subprocess.run(["git", "-C", root, "diff", "-M", "-U0", "--no-color", base, head],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace").stdout
    renames, hunks, cur, src = {}, collections.defaultdict(list), None, None
    for line in out.splitlines():
        if line.startswith("diff --git "):
            cur = None
        elif line.startswith("rename from "):
            src = line[len("rename from "):]
        elif line.startswith("rename to "):
            renames[src] = line[len("rename to "):]
        elif line.startswith("--- "):
            cur = line[6:] if line.startswith("--- a/") else None
        elif line.startswith("@@") and cur:
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            hunks[cur].append((int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1)))

    def carry(f, ln):
        shift = 0
        for o, oc, n, nc in hunks.get(f, ()):
            if oc == 0:
                if ln > o:
                    shift = n + nc - 1 - o
                continue
            if ln < o:
                break
            if ln < o + oc:
                return renames.get(f, f), (n + ln - o if oc == nc else None)
            # A pure deletion reads "+n,0": the first line after it is n + 1.
            shift = (n + nc if nc else n + 1) - (o + oc)
        return renames.get(f, f), ln + shift
    return carry


class Tree:
    """File texts and names of one commit, read lazily."""

    def __init__(self, root, commit):
        self.root, self.commit, self.texts = root, commit, {}
        out = subprocess.run(["git", "-C", root, "ls-tree", "-r", "--name-only", commit],
                             capture_output=True, text=True, encoding="utf-8").stdout
        self.names = set(out.splitlines())

    def lines(self, path):
        if path not in self.texts:
            out = subprocess.run(["git", "-C", self.root, "show", f"{self.commit}:{path}"],
                                 capture_output=True, text=True, encoding="utf-8",
                                 errors="replace")
            self.texts[path] = ([x.rstrip() for x in out.stdout.splitlines()]
                                if out.returncode == 0 else None)
        return self.texts[path]


# Windows tried in order, as (lines before, lines after) the site line. A joined header loses
# its guard or `#pragma once`, so shorter and one-sided windows follow the centered one.
WINDOWS = ((2, 2), (1, 1), (0, 2), (2, 0))


def window(lines, ln, before, after):
    b = min(before, ln - 1)
    return tuple(lines[ln - 1 - b:ln + after]), b


def step_map(root, base, head, old, new):
    """Carries (file, line) across one commit, with the content fallback."""
    carry = line_map(root, base, head)
    out = subprocess.run(["git", "-C", root, "diff", "-M", "--name-only", "--diff-filter=AMR",
                          base, head], capture_output=True, text=True,
                         encoding="utf-8").stdout
    written = out.splitlines()

    def find(f, ln, g):
        src = old.lines(f)
        if src is None or not 1 <= ln <= len(src):
            return None
        cands = ([g] if g in new.names else []) + [w for w in written if w != g]
        for b, k in WINDOWS:
            win, before = window(src, ln, b, k)
            if len(win) < 3:
                continue
            hits = []
            for c in cands:
                text = new.lines(c)
                if text is None:
                    continue
                for i in range(len(text) - len(win) + 1):
                    if tuple(text[i:i + len(win)]) == win:
                        hits.append((c, i + 1 + before))
                if hits and c == g:
                    break
            if len(hits) == 1:
                return hits[0]
        return None

    def carry2(f, ln):
        g, m = carry(f, ln)
        if m is not None and g in new.names:
            return g, m
        hit = find(f, ln, g)
        return hit if hit else (g, None)
    return carry2


def chain_map(root, base, head):
    """Composes `step_map` over the first-parent commits from BASE to HEAD."""
    out = subprocess.run(["git", "-C", root, "rev-list", "--reverse", "--first-parent",
                          f"{base}..{head}"], capture_output=True, text=True,
                         encoding="utf-8").stdout
    commits = [base] + out.split()
    trees = [Tree(root, c) for c in commits]
    steps = [step_map(root, a.commit, b.commit, a, b) for a, b in zip(trees, trees[1:])]

    def carry(f, ln):
        for step in steps:
            f, ln = step(f, ln)
            if ln is None:
                return f, None
        return f, ln
    return carry


def cmd_compare(a):
    before, after = load(a.before), load(a.after)
    if a.git:
        carry = chain_map(a.root, *a.git)
        moved, lost = collections.Counter(), 0
        for (f, ln, o, v), n in before.items():
            g, m = carry(f, ln)
            if m is None:
                lost += n
            else:
                moved[(g, m, o, v)] += n
        before = moved
        if lost:
            print(f"{lost} instantiations sit on lines rewritten with a different line count")
    keys = sorted(set(before) | set(after))
    diffs = [(k, before.get(k, 0), after.get(k, 0)) for k in keys
             if before.get(k, 0) != after.get(k, 0)]
    print(f"rows: before {len(before)}, after {len(after)}, differing {len(diffs)}")
    for (f, ln, o, v), b, h in diffs[:a.show]:
        print(f"  {f}:{ln} #{o} value={v}: {b} -> {h}")
    return 1 if diffs else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("commit")
    r.add_argument("--db", default="build-tooling/compile_commands.json")
    r.add_argument("--configure", action="store_true",
                   help="configure the extracted commit with the tooling preset and use its "
                        "compile database instead of --db")
    r.add_argument("--out", required=True)
    r.add_argument("--jobs", type=int, default=2)
    r.add_argument("--scratch", default=None, help="directory for the instrumented copy")
    r.add_argument("--keep", action="store_true", help="keep the instrumented copy")
    r.add_argument("--verbose", action="store_true")
    r.add_argument("files", nargs="*")
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--git", nargs=2, metavar=("BASE", "HEAD"))
    c.add_argument("--show", type=int, default=40)
    a = ap.parse_args()
    sys.exit(cmd_record(a) if a.cmd == "record" else cmd_compare(a))


if __name__ == "__main__":
    main()
