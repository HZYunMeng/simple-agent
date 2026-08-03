"""Tests for approval summaries and terminal decisions."""

from __future__ import annotations

import unittest

from simple_agent import ApprovalPolicy, TerminalApprover


class ApprovalPolicyTests(unittest.TestCase):
    def test_only_write_tools_require_approval_by_default(self) -> None:
        policy = ApprovalPolicy()

        self.assertTrue(policy.requires_approval("create_directory"))
        self.assertTrue(policy.requires_approval("create_file"))
        self.assertTrue(policy.requires_approval("apply_patch"))
        self.assertFalse(policy.requires_approval("read_file"))
        self.assertFalse(policy.requires_approval("check_syntax"))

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
