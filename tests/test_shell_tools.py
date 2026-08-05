"""Functional and policy tests for restricted Shell execution."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simple_agent import (
    ShellSecurityError,
    ShellTools,
    ToolRegistry,
    WorkspaceSecurityError,
    WorkspaceTools,
)


class ShellToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_directory.name)
        self.workspace = WorkspaceTools(self.root)
        self.shell = ShellTools(
            self.workspace,
            max_timeout_seconds=10,
            max_output_characters=100,
        )

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_runs_workspace_python_script_without_shell_parsing(self) -> None:
        (self.root / "hello.py").write_text(
            'print("shell tool works")\n', encoding="utf-8"
        )

        result = self.shell.run_shell("python", ["hello.py"], ".", 5)

        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["stdout"].strip(), "shell tool works")

    def test_allows_safe_python_module_and_rejects_arbitrary_code(self) -> None:
        result = self.shell.run_shell("python", ["-m", "compileall", "-q", "."], ".", 5)
        self.assertEqual(result["exit_code"], 0)

        with self.assertRaises(ShellSecurityError):
            self.shell.run_shell("python", ["-c", "print('unsafe')"], ".", 5)
        with self.assertRaises(ShellSecurityError):
            self.shell.run_shell("python", ["-m", "pip", "install", "x"], ".", 5)

    def test_rejects_shell_operators_unknown_programs_and_path_escape(self) -> None:
        with self.assertRaises(ShellSecurityError):
            self.shell.run_shell("powershell", ["Get-ChildItem"], ".", 5)
        with self.assertRaises(ShellSecurityError):
            self.shell.run_shell("python", ["hello.py", "&&", "whoami"], ".", 5)
        with self.assertRaises(WorkspaceSecurityError):
            self.shell.run_shell("python", ["../outside.py"], ".", 5)
        with self.assertRaises(WorkspaceSecurityError):
            self.shell.run_shell("python", ["hello.py"], "..", 5)

    def test_git_is_limited_to_read_only_subcommands(self) -> None:
        with self.assertRaises(ShellSecurityError):
            self.shell.run_shell("git", ["reset", "--hard"], ".", 5)
        with self.assertRaises(ShellSecurityError):
            self.shell.run_shell("git", ["push"], ".", 5)

    def test_child_environment_removes_common_secret_variables(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "secret",
                "PYTHONPATH": "untrusted",
                "SAFE_VALUE": "visible",
            },
            clear=True,
        ):
            environment = self.shell._sanitized_environment()

        self.assertNotIn("OPENAI_API_KEY", environment)
        self.assertNotIn("PYTHONPATH", environment)
        self.assertEqual(environment["SAFE_VALUE"], "visible")

    def test_registers_shell_tool(self) -> None:
        registry = ToolRegistry()
        self.shell.register(registry)

        definition = registry.definitions()[0]["function"]
        self.assertEqual(definition["name"], "run_shell")
        self.assertEqual(
            definition["parameters"]["properties"]["program"]["enum"],
            ["git", "mypy", "pytest", "python", "ruff"],
        )

    def test_preflight_rejects_python_c_before_execution(self) -> None:
        with self.assertRaises(ShellSecurityError):
            self.shell.validate_run_shell(
                "python",
                ["-c", "open('file.py', 'w').write('x')"],
                ".",
                5,
            )


if __name__ == "__main__":
    unittest.main()
