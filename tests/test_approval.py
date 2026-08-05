"""Tests for approval summaries and terminal decisions."""

from __future__ import annotations

import unittest

from simple_agent import ApprovalPolicy, TerminalApprover


class ApprovalPolicyTests(unittest.TestCase):
    def test_default_policy_approves_mutation_and_shell_tools(self) -> None:
        policy = ApprovalPolicy()

        self.assertFalse(policy.requires_approval("create_directory"))
        self.assertFalse(policy.requires_approval("create_file"))
        self.assertTrue(policy.requires_approval("apply_patch"))
        self.assertTrue(policy.requires_approval("replace_file"))
        self.assertTrue(policy.requires_approval("delete_file"))
        self.assertTrue(policy.requires_approval("run_shell"))
        self.assertFalse(policy.requires_approval("read_file"))
        self.assertFalse(policy.requires_approval("check_syntax"))

    def test_delete_and_shell_summaries_show_risk_context(self) -> None:
        policy = ApprovalPolicy()

        deletion = policy.build_request("delete_file", {"path": "old.py"})
        shell = policy.build_request(
            "run_shell",
            {
                "program": "python",
                "arguments": ["-m", "unittest"],
                "working_directory": ".",
                "timeout_seconds": 60,
            },
        )

        self.assertIn("Delete file", deletion.summary)
        self.assertIn("old.py", deletion.summary)
        self.assertIn("Run command", shell.summary)
        self.assertIn("may execute workspace code", shell.summary)

    def test_replace_file_summary_shows_complete_content_preview(self) -> None:
        request = ApprovalPolicy().build_request(
            "replace_file",
            {"path": "test/test.py", "content": "print('new')\n"},
        )

        self.assertIn("Replace file contents", request.summary)
        self.assertIn("test/test.py", request.summary)
        self.assertIn("print('new')", request.summary)

    def test_summary_is_bounded_and_fingerprint_is_stable(self) -> None:
        policy = ApprovalPolicy(preview_characters=10)
        arguments = {"path": "demo.py", "content": "x" * 50}

        first = policy.build_request("create_file", arguments)
        second = policy.build_request("create_file", dict(reversed(list(arguments.items()))))

        self.assertIn("40 characters omitted", first.summary)
        self.assertEqual(first.fingerprint, second.fingerprint)


class TerminalApproverTests(unittest.TestCase):
    def test_yes_approves_and_default_input_denies(self) -> None:
        request = ApprovalPolicy().build_request(
            "create_directory", {"path": "demo"}
        )
        output: list[str] = []

        approved = TerminalApprover(
            input_function=lambda _prompt: "yes",
            output_function=output.append,
        ).approve(request)
        denied = TerminalApprover(
            input_function=lambda _prompt: "",
            output_function=output.append,
        ).approve(request)

        self.assertTrue(approved.approved)
        self.assertFalse(denied.approved)
        self.assertIn("Operation: Create directory", output[1])


if __name__ == "__main__":
    unittest.main()
