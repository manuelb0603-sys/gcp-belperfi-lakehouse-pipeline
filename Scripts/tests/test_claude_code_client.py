"""The claude_code provider (headless Claude Code) with a fake runner: no real claude call is made."""
import json
import os
import subprocess
import types
import unittest
from unittest import mock

from finance import model_clients
from finance.model_clients import ClaudeCodeClient, EmptyModelResponse, build_model_client, resolve_model_role

SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string"}}}


class FakeRunner:
    def __init__(self, stdout="", returncode=0, stderr="", raises=None):
        self.stdout, self.returncode, self.stderr, self.raises = stdout, returncode, stderr, raises
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.raises:
            raise self.raises
        return types.SimpleNamespace(stdout=self.stdout, stderr=self.stderr, returncode=self.returncode)


def reply(**fields):
    base = {"type": "result", "is_error": False, "result": "", "total_cost_usd": 0.0123, "duration_ms": 900,
            "usage": {"input_tokens": 10, "output_tokens": 5}}
    return json.dumps({**base, **fields})


class ClaudeCodeClientTests(unittest.TestCase):
    def client(self, runner):
        return ClaudeCodeClient("claude-haiku-4-5", default_timeout=30, executable="claude", runner=runner)

    def test_command_has_no_tools_no_mcp_no_session_and_the_schema(self):
        runner = FakeRunner(reply(structured_output={"verdict": "pass"}))
        self.client(runner).generate("report", system="you validate", json_schema=SCHEMA)
        command, kwargs = runner.calls[0]
        self.assertEqual(command[:2], ["claude", "-p"])
        self.assertEqual(command[command.index("--tools") + 1], "")
        for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"):
            self.assertIn(flag, command)
        self.assertEqual(command[command.index("--setting-sources") + 1], "")  # no user CLAUDE.md, memory or hooks
        self.assertNotIn("--bare", command)  # --bare can't use the subscription sign-in
        self.assertEqual(command[command.index("--model") + 1], "claude-haiku-4-5")
        self.assertEqual(command[command.index("--system-prompt") + 1], "you validate")
        self.assertEqual(json.loads(command[command.index("--json-schema") + 1]), SCHEMA)
        self.assertEqual(kwargs["input"], "report")

    def test_api_key_is_removed_so_the_subscription_is_used(self):
        runner = FakeRunner(reply(result="ok"))
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "made-up-expired", "ANTHROPIC_AUTH_TOKEN": "x"}):
            self.client(runner).generate("hi")
        env = runner.calls[0][1]["env"]
        self.assertNotIn("ANTHROPIC_API_KEY", env)
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN", env)

    def test_structured_output_is_returned_as_json_text_with_notional_cost(self):
        out = self.client(FakeRunner(reply(structured_output={"verdict": "pass"}))).generate("r", json_schema=SCHEMA)
        self.assertEqual(json.loads(out), {"verdict": "pass"})
        self.assertEqual((out.provider, out.done_reason, out.eval_count), ("claude_code", "stop", 5))
        self.assertEqual(out.metadata["billing"], "subscription")
        self.assertAlmostEqual(out.metadata["notional_cost_usd"], 0.0123)

    def test_prompt_tokens_include_cached_tokens(self):
        usage = {"input_tokens": 10, "cache_creation_input_tokens": 9000, "cache_read_input_tokens": 500, "output_tokens": 7}
        out = self.client(FakeRunner(reply(result="ok", usage=usage))).generate("x")
        self.assertEqual((out.prompt_eval_count, out.eval_count), (9510, 7))

    def test_without_a_schema_the_plain_result_is_returned(self):
        runner = FakeRunner(reply(result="plain answer"))
        self.assertEqual(self.client(runner).generate("q"), "plain answer")
        self.assertNotIn("--json-schema", runner.calls[0][0])

    def test_failures_map_to_the_harness_retry_rules(self):
        with self.assertRaises(TimeoutError):
            self.client(FakeRunner(raises=subprocess.TimeoutExpired("claude", 30))).generate("x")
        with self.assertRaises(ConnectionError):
            self.client(FakeRunner("not json", returncode=1, stderr="boom")).generate("x")
        with self.assertRaises(ConnectionError) as limit:
            self.client(FakeRunner(reply(is_error=True, result="You've hit your session limit · resets 7pm"))).generate("x")
        self.assertIn("usage limit", str(limit.exception))
        with self.assertRaises(ConnectionError) as subtype:
            self.client(FakeRunner(reply(is_error=True, subtype="error_max_structured_output_retries"))).generate("x")
        self.assertIn("error_max_structured_output_retries", str(subtype.exception))
        with self.assertRaises(ConnectionError):
            self.client(FakeRunner("[1, 2]")).generate("x")
        with self.assertRaises(EmptyModelResponse):
            self.client(FakeRunner(reply(result="  "))).generate("x")

    def test_missing_claude_command_is_a_connection_error(self):
        with mock.patch.object(model_clients.shutil, "which", return_value=None):
            with self.assertRaises(ConnectionError):
                ClaudeCodeClient("haiku").command(None, None)


class ClaudeCodeRoleTests(unittest.TestCase):
    def config(self, role):
        return {"model_name": "gemma4:e4b", "model_server_url": "http://h:11434",
                "model_roles": {role: {"provider": "claude_code", "model": "claude-haiku-4-5", "timeout": 300}}}

    def test_validator_and_eval_can_use_claude_code(self):
        for role in ("validator", "eval"):
            client = build_model_client(self.config(role), role)
            self.assertIsInstance(client, ClaudeCodeClient)
            self.assertEqual((client.model, client.default_timeout), ("claude-haiku-4-5", 300))

    def test_author_and_chat_are_refused(self):
        for role in ("author", "chat"):
            with self.assertRaises(ValueError) as raised:
                resolve_model_role(self.config(role), role)
            self.assertIn("tool calling", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
