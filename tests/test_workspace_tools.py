"""Functional and security tests for restricted workspace file tools."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simple_agent import ToolRegistry, WorkspaceSecurityError, WorkspaceTools


class WorkspaceToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)
        self.tools = WorkspaceTools(self.root, max_file_bytes=100, max_entries=10)

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_creates_lists_reads_and_checks_python_file(self) -> None:
        directory = self.tools.create_directory("demo")
        created = self.tools.create_file("demo/hello.py", 'print("hello")\n')

        listing = self.tools.list_directory("demo")
        read = self.tools.read_file("demo/hello.py")
        syntax = self.tools.check_syntax("demo/hello.py")

        self.assertTrue(directory["created"])
        self.assertEqual(created["path"], "demo/hello.py")
        self.assertEqual(listing["entries"][0]["name"], "hello.py")
        self.assertEqual(read["content"], 'print("hello")\n')
        self.assertTrue(syntax["valid"])

    def test_never_overwrites_an_existing_file(self) -> None:
        self.tools.create_file("existing.py", "value = 1\n")

        with self.assertRaises(FileExistsError):
            self.tools.create_file("existing.py", "value = 2\n")

        self.assertEqual((self.root / "existing.py").read_text(), "value = 1\n")

    def test_rejects_absolute_and_escaping_paths(self) -> None:
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.create_file(str((self.root / "absolute.py").resolve()), "")
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.create_file("../outside.py", "")

    def test_rejects_sensitive_paths(self) -> None:
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.create_file(".env", "SECRET=value")
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.create_file("private.pem", "secret")
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.list_directory(".git")

    def test_requires_parent_directory_and_enforces_size_limit(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.tools.create_file("missing/file.py", "")
        with self.assertRaises(ValueError):
            self.tools.create_file("large.txt", "x" * 101)

    def test_reports_invalid_syntax_without_executing_code(self) -> None:
        self.tools.create_file("broken.py", "def broken(:\n    pass\n")

        result = self.tools.check_syntax("broken.py")

        self.assertFalse(result["valid"])
        self.assertEqual(result["error"], "SyntaxError")

    def test_applies_exact_patch_and_returns_diff(self) -> None:
        self.tools.create_file("hello.py", 'print("Hello")\n')
        self.tools.read_file("hello.py")

        result = self.tools.apply_patch(
            "hello.py",
            'print("Hello")',
            'print("Hello, Python")',
            1,
        )

        self.assertEqual(result["replacements"], 1)
        self.assertIn('-print("Hello")', result["diff"])
        self.assertIn('+print("Hello, Python")', result["diff"])
        self.assertEqual(
            (self.root / "hello.py").read_text(),
            'print("Hello, Python")\n',
        )

    def test_patch_requires_a_fresh_read(self) -> None:
        self.tools.create_file("hello.py", 'print("Hello")\n')

        with self.assertRaises(WorkspaceSecurityError):
            self.tools.apply_patch("hello.py", "Hello", "Hi", 1)

        self.tools.read_file("hello.py")
        self.tools.apply_patch("hello.py", "Hello", "Hi", 1)
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.apply_patch("hello.py", "Hi", "Welcome", 1)

    def test_patch_rejects_ambiguous_or_empty_old_text(self) -> None:
        self.tools.create_file("values.txt", "same\nsame\n")
        self.tools.read_file("values.txt")

        with self.assertRaisesRegex(ValueError, "found 2"):
            self.tools.apply_patch("values.txt", "same", "new", 1)
        with self.assertRaisesRegex(ValueError, "only when the current file is empty"):
            self.tools.apply_patch("values.txt", "", "new", 1)

    def test_patch_can_populate_a_previously_read_empty_file(self) -> None:
        self.tools.create_file("empty.py", "")
        self.tools.read_file("empty.py")

        result = self.tools.apply_patch(
            "empty.py",
            "",
            "def multiply(a, b):\n    return a * b\n",
            1,
        )

        self.assertEqual(result["replacements"], 1)
        self.assertEqual(
            (self.root / "empty.py").read_text(encoding="utf-8"),
            "def multiply(a, b):\n    return a * b\n",
        )

    def test_replace_file_writes_complete_content_after_read(self) -> None:
        self.tools.create_file("program.py", "old content\n")
        self.tools.read_file("program.py")

        result = self.tools.replace_file(
            "program.py",
            "def multiply(a, b):\n    return a * b\n",
        )

        self.assertTrue(result["replaced"])
        self.assertIn("-old content", result["diff"])
        self.assertIn("+def multiply", result["diff"])
        self.assertEqual(
            (self.root / "program.py").read_text(encoding="utf-8"),
            "def multiply(a, b):\n    return a * b\n",
        )

    def test_replace_file_requires_fresh_read(self) -> None:
        self.tools.create_file("program.py", "old\n")
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.replace_file("program.py", "new\n")

        self.tools.read_file("program.py")
        (self.root / "program.py").write_text("external\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "changed after read_file"):
            self.tools.replace_file("program.py", "new\n")
        self.assertEqual(
            (self.root / "program.py").read_text(encoding="utf-8"),
            "external\n",
        )

    def test_patch_detects_external_change_after_read(self) -> None:
        self.tools.create_file("hello.py", 'print("Hello")\n')
        self.tools.read_file("hello.py")
        (self.root / "hello.py").write_text('print("Changed elsewhere")\n')

        with self.assertRaisesRegex(RuntimeError, "changed after read_file"):
            self.tools.apply_patch("hello.py", "Hello", "Hi", 1)

        self.assertEqual(
            (self.root / "hello.py").read_text(),
            'print("Changed elsewhere")\n',
        )

    def test_patch_enforces_result_size_limit_without_changing_file(self) -> None:
        original = "small\n"
        self.tools.create_file("value.txt", original)
        self.tools.read_file("value.txt")

        with self.assertRaisesRegex(ValueError, "Patched file is too large"):
            self.tools.apply_patch("value.txt", "small", "x" * 101, 1)

        self.assertEqual((self.root / "value.txt").read_text(), original)

    def test_deletes_only_a_freshly_read_file(self) -> None:
        self.tools.create_file("obsolete.py", "value = 1\n")
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.delete_file("obsolete.py")

        self.tools.read_file("obsolete.py")
        result = self.tools.delete_file("obsolete.py")

        self.assertTrue(result["deleted"])
        self.assertFalse((self.root / "obsolete.py").exists())

    def test_delete_rejects_directory_and_stale_file(self) -> None:
        self.tools.create_directory("folder")
        with self.assertRaises(WorkspaceSecurityError):
            self.tools.delete_file("folder")

        self.tools.create_file("stale.txt", "before\n")
        self.tools.read_file("stale.txt")
        (self.root / "stale.txt").write_text("after\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "changed after read_file"):
            self.tools.delete_file("stale.txt")
        self.assertTrue((self.root / "stale.txt").exists())

    def test_registers_all_workspace_tools(self) -> None:
        registry = ToolRegistry()

        self.tools.register(registry)

        names = {item["function"]["name"] for item in registry.definitions()}
        self.assertEqual(
            names,
            {
                "list_directory",
                "create_directory",
                "create_file",
                "read_file",
                "apply_patch",
                "replace_file",
                "check_syntax",
                "delete_file",
            },
        )


if __name__ == "__main__":
    unittest.main()
