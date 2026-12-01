"""Tests for the leak guard's own matching.

    python -m unittest discover -s .github/leak_guard -v

Stdlib only, so CI needs no install. Every refused sample is assembled at
run time from split strings: this file is scanned by the guard like any
other, and a literal token shape here would also trip GitHub's own secret
scanning on push.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leak_guard as g  # noqa: E402

DOMAIN = "gr" + "ab.techno" + "logy"
OWNER = "ar" + "birk"
BOT = "mr" + "claude" + "anderson"
MACHINE = "bif" + "rost"

#: (expected kind, sample). One per refused kind; several for the names.
REFUSED = (
    ("staging domain", f"see https://{DOMAIN}/app"),
    ("staging domain", f"wss://staging.{DOMAIN}/ws"),
    ("staging domain", DOMAIN.upper()),
    ("personal name or handle", f"reported by @{OWNER}"),
    ("personal name or handle", f"Copyright (c) 2026 Jane {OWNER.capitalize()}"),
    ("personal name or handle", f"git commit --author={BOT}"),
    ("personal name or handle", f"ssh {MACHINE.capitalize()}.local"),
    ("private key", "-----BEGIN " + "RSA PRIVATE" + " KEY-----"),
    ("private key", "-----BEGIN " + "OPENSSH PRIVATE" + " KEY-----"),
    ("AWS access key", "AK" + "IA" + "Q3EGRXZ7LMN4PT2V"),
    ("GitHub token", "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"),
    ("GitHub token", "github" + "_pat_" + "11ABCDEFG0123456789_abcdefghijklmnop"),
    ("LLM provider API key", "sk" + "-ant-" + "api03-Zx9Yw8Vu7Ts6Rq5Po4Nm3"),
    ("LLM provider API key", "sk" + "-or-" + "v1-0123456789abcdef0123456789"),
    ("Google API key", "AI" + "za" + "SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q"),
    ("Slack token", "xo" + "xb-" + "1234567890-abcdefghij"),
    ("Stripe key", "sk" + "_live_" + "a1b2c3d4e5f6g7h8i9j0"),
    ("Hugging Face token", "h" + "f_" + "AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
    ("Fly.io token", "Fly" + "V1 fm2_" + "lJPECAAAAAAAA"),
    ("JWT", "ey" + "JhbGciOiJIUzI1NiJ9." + "ey" + "JzdWIiOiIxMjM0In0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"),
    ("connection string with a password", "postgres://app:" + "h7Gk2pQz9" + "@db.internal:5432/app"),
    ("connection string with a password", "redis://default:" + "Tr0ub4dor3" + "@cache.example:6379"),
    ("hard-coded secret", 'API_KEY = "' + "Qm9vZ2xlR29vZ2xl" + "1234567890abc" + '"'),
    ("hard-coded secret", '"client_secret": "' + "a8f5f167f44f4964e6c998dee827110c" + '"'),
)

#: Product and agent names, and look-alikes that must not be read as leaks.
ALLOWED = (
    "ginnung", "Ginnung", "GINNUNG", "ginnung-tech", "https://ginnung.tech/f/P0002",
    "https://api.ginnung.tech", "github.com/ginnung-tech/lite-step",
    "Freja", "Freya", "Heimdal", "Gróa", "Groa", "minion", "minions", "lite-step", "Lite-STEP",
    "https://example.technology/", "grab the technology",           # near the domain
    "skip-this-step-and-continue-to-the-next",                      # sk- prefix, not a key
    "https://user:pass@api.ginnung.tech",                           # placeholder password
    "postgres://user:password@localhost/db",
    "postgres://app:${DB_PASSWORD}@db/app", "postgres://app:<password>@db/app",
    "postgres://localhost:5432/app",                                # no credentials at all
    'const GIT_TOKEN_SECRET_KEY = "litestep.ginnungClientToken";',  # a key NAME, not a value
    "password = os.environ['DB_PASSWORD']",
)

#: The line MIT requires, in the shape the licence files carry it. The name
#: is built from the refused surname so it is exactly the case the allow-list
#: exists for.
COPYRIGHT = f"Copyright (c) 2026 Jane {OWNER.capitalize()}"


def kinds(where: str, text: str) -> list[str]:
    return [h.kind for h in g.scan_text(where, text)]


class Refused(unittest.TestCase):
    def test_each_refused_kind_is_caught_and_named(self) -> None:
        # Subtests name the sample by index: a failure must not print it.
        for i, (kind, sample) in enumerate(REFUSED):
            with self.subTest(kind=kind, sample_index=i):
                self.assertIn(kind, kinds("src/x.py", f"x = 1\n{sample}\n"))

    def test_the_hit_names_file_and_line(self) -> None:
        (hit,) = g.scan_text("src/x.py", f"a\nb\nhost = '{DOMAIN}'\n")
        self.assertEqual((hit.where, hit.line), ("src/x.py", 3))

    def test_every_rule_has_a_sample(self) -> None:
        """A rule added without a refused sample is a rule nobody saw fire."""
        for i, (kind, pattern) in enumerate(g.RULES):
            with self.subTest(rule_index=i, kind=kind):
                self.assertTrue(any(k == kind and pattern.search(s) for k, s in REFUSED))

    def test_a_refused_name_in_a_file_path_is_caught_and_redacted(self) -> None:
        (hit,) = g.scan_path_name(f"notes/{OWNER}-todo.md")
        self.assertEqual((hit.where, hit.line), ("notes/***-todo.md", 0))

    def test_two_shapes_of_one_kind_on_one_line_are_one_hit(self) -> None:
        line = ("gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8 "
                + "github" + "_pat_" + "11ABCDEFG0123456789_abcdefghijk")
        self.assertEqual(kinds("x.env", line), ["GitHub token"])


class Allowed(unittest.TestCase):
    def test_product_names_and_look_alikes_pass(self) -> None:
        for text in ALLOWED:
            with self.subTest(text=text):
                self.assertEqual(kinds("src/x.py", f"{text}\n"), [])

    def test_the_licence_copyright_line_passes(self) -> None:
        for path in sorted(g.LICENSE_FILES):
            with self.subTest(path=path):
                self.assertEqual(kinds(path, f"MIT License\n\n{COPYRIGHT}\n"), [])

    def test_the_same_line_outside_a_licence_file_is_caught(self) -> None:
        self.assertEqual(kinds("README.md", COPYRIGHT), ["personal name or handle"])
        self.assertEqual(kinds("docs/LICENSE", COPYRIGHT), ["personal name or handle"])

    def test_any_other_line_in_a_licence_file_is_still_scanned(self) -> None:
        text = f"{COPYRIGHT}\nContact {OWNER} at {DOMAIN}\n"
        self.assertEqual(kinds("LICENSE", text), ["staging domain", "personal name or handle"])

    def test_an_ifc_globalid_cannot_spell_a_name(self) -> None:
        guid = "'1o$" + OWNER + "_XD1PfREjAP_1'"
        self.assertEqual(len(guid), 24)  # 22 characters between the quotes
        line = f"#12=IFCWALL({guid},$,'Wall',$,$,#5,#9,$,$);"
        self.assertEqual(kinds("model/out.ifc", line), [])
        self.assertTrue(kinds("model/out.txt", line), "only .ifc GlobalIds are blanked")
        self.assertTrue(kinds("model/out.ifc", f"#13=IFCWALL($,$,'{OWNER} wall');"),
                        "the rest of an IFC is still scanned")


class Diff(unittest.TestCase):
    def test_added_lines_carry_their_new_line_numbers(self) -> None:
        diff = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -3,0 +4,2 @@\n+four\n+five\n"
            "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
        )
        self.assertEqual(g.parse_added_lines(diff), {"a.py": [(4, "four"), (5, "five")]})

    def test_an_added_line_starting_with_plus_plus_is_not_a_header(self) -> None:
        """``-U0`` renders an added "++ x" as "+++ x"; it must stay a line of
        the same file, and the lines after it must still be read."""
        diff = (
            "diff --git a/a.md b/a.md\n--- a/a.md\n+++ b/a.md\n"
            "@@ -0,0 +1,2 @@\n+++ heading\n+after\n"
        )
        self.assertEqual(g.parse_added_lines(diff), {"a.md": [(1, "++ heading"), (2, "after")]})

    def test_a_pull_request_is_scanned_lines_and_messages(self) -> None:
        """End to end through git: an added line, a pure rename, a commit message."""
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args: str) -> str:
                env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}
                return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=tmp,
                                      check=True, capture_output=True, text=True, env=env).stdout

            git("init", "-q")
            Path(tmp, "LICENSE").write_text(f"{COPYRIGHT}\n", encoding="utf-8")
            Path(tmp, "a.py").write_text("x = 1\n", encoding="utf-8")
            Path(tmp, "notes.md").write_text("notes\n", encoding="utf-8")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD").strip()
            Path(tmp, "a.py").write_text(f"x = 1\nhost = '{DOMAIN}'\n", encoding="utf-8")
            git("commit", "-qam", f"feat: thanks {OWNER}")
            git("mv", "notes.md", f"notes-{OWNER}.md")  # a rename adds no lines
            git("commit", "-qm", "docs: rename")

            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                scanned, hits = g.scan_diff(base)
                tree_scanned, tree_hits = g.scan_tree()
            finally:
                os.chdir(cwd)

        # a.py's added lines, the two changed paths, the two commits
        self.assertEqual(scanned, 5)
        files = [(h.where, h.line, h.kind) for h in hits if not h.where.startswith("commit ")]
        self.assertEqual(files, [("a.py", 2, "staging domain"),
                                 ("notes-***.md", 0, "personal name or handle")],
                         "the added line, and the name a pure rename introduced (redacted)")
        commits = [(h.line, h.kind) for h in hits if h.where.startswith("commit ")]
        self.assertEqual(commits, [(1, "personal name or handle")])
        self.assertEqual(tree_scanned, 3)
        self.assertEqual(sorted((h.where, h.kind) for h in tree_hits),
                         [("a.py", "staging domain"), ("notes-***.md", "personal name or handle")],
                         "the LICENSE line is allowed in the tree scan too")


class Exit(unittest.TestCase):
    def test_nothing_scanned_is_not_a_pass(self) -> None:
        self.assertEqual(g.report("tree", 0, []), 2)

    def test_hits_fail_and_the_matched_text_is_never_printed(self) -> None:
        secret = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
        hits = g.scan_text("cfg.env", f"TOKEN={secret}\n")
        from io import StringIO
        err, real = StringIO(), sys.stderr
        sys.stderr = err
        try:
            self.assertEqual(g.report("tree", 1, hits), 1)
        finally:
            sys.stderr = real
        self.assertIn("cfg.env:1: GitHub token", err.getvalue())
        self.assertNotIn(secret[4:], err.getvalue())

    def test_clean_passes(self) -> None:
        self.assertEqual(g.report("tree", 3, []), 0)

    def test_bad_usage_is_an_error(self) -> None:
        self.assertEqual(g.main([]), 2)
        self.assertEqual(g.main(["diff"]), 2)


if __name__ == "__main__":
    unittest.main()
