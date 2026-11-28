import json
import tempfile
import unittest
from pathlib import Path

from agent_loops import events, learn, traces
from agent_loops.agent_loop import StepLimitReached, run_agent_loop
from agent_loops.verify import Check, run_with_verification


def scripted(replies):
    replies = iter(replies)
    return lambda messages: next(replies)


class AgentLoopTests(unittest.TestCase):
    def test_runs_tool_then_answers(self):
        model = scripted([
            {"content": "", "tool_calls": [{"name": "add", "args": {"a": 2, "b": 3}}]},
            {"content": "The answer is 5."},
        ])
        result = run_agent_loop(model, {"add": lambda a, b: a + b}, "What is 2 + 3?")
        self.assertEqual(result["answer"], "The answer is 5.")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["messages"][2], {"role": "tool", "name": "add", "content": "5"})

    def test_tool_errors_go_back_to_the_model(self):
        def boom():
            raise ValueError("bad input")
        model = scripted([
            {"content": "", "tool_calls": [{"name": "boom", "args": {}}, {"name": "nope", "args": {}}]},
            {"content": "done"},
        ])
        result = run_agent_loop(model, {"boom": boom}, "go")
        self.assertIn("ValueError: bad input", result["messages"][2]["content"])
        self.assertIn("unknown tool", result["messages"][3]["content"])

    def test_step_limit(self):
        model = lambda messages: {"content": "", "tool_calls": [{"name": "noop", "args": {}}]}
        with self.assertRaises(StepLimitReached):
            run_agent_loop(model, {"noop": lambda: "ok"}, "go", max_steps=3)


SHOUT = Check("uppercase", lambda task, out: "" if out.isupper() else "Use capital letters.",
              "Always answer in capital letters.")


class VerificationTests(unittest.TestCase):
    def test_retries_with_feedback_until_checks_pass(self):
        prompts = []

        def worker(prompt):
            prompts.append(prompt)
            return "HELLO" if "rejected" in prompt else "hello"

        result = run_with_verification(worker, [SHOUT], {"prompt": "Say hello"})
        self.assertTrue(result["passed"])
        self.assertEqual(result["output"], "HELLO")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertIn("Use capital letters.", prompts[1])

    def test_gives_up_after_max_attempts(self):
        result = run_with_verification(lambda p: "hello", [SHOUT], {"prompt": "x"}, max_attempts=2)
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["attempts"]), 2)


class EventTests(unittest.TestCase):
    def test_events_are_routed_and_moved(self):
        with tempfile.TemporaryDirectory() as tmp:
            inbox = Path(tmp)
            (inbox / "a.json").write_text(json.dumps({"type": "greet", "payload": {"name": "Ada"}}))
            (inbox / "b.json").write_text(json.dumps({"type": "unknown"}))
            (inbox / "c.json").write_text("{not json")
            seen = []
            counts = events.run_once(inbox, {"greet": seen.append})
            self.assertEqual(seen, [{"name": "Ada"}])
            self.assertEqual(counts, {"done": 1, "failed": 2})
            self.assertTrue((inbox / "done" / "a.json").exists())
            self.assertIn("No handler", (inbox / "failed" / "b.error.txt").read_text())
            self.assertEqual(events.run_once(inbox, {"greet": seen.append}), {"done": 0, "failed": 0})


class LearningTests(unittest.TestCase):
    def test_recurring_failures_become_lessons_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_file, lessons_file = Path(tmp) / "t.jsonl", Path(tmp) / "lessons.md"
            for n in range(3):
                worker = lambda p: "HELLO" if "rejected" in p else "hello"
                traces.record(trace_file, f"run-{n}",
                              run_with_verification(worker, [SHOUT], {"prompt": "Say hello"}))
            summary = learn.summarize(traces.load(trace_file))
            self.assertEqual(summary["passed"], 3)
            self.assertEqual(summary["passed_first_try"], 0)
            self.assertEqual(summary["first_attempt_failures"], {"uppercase": 3})

            lessons = learn.propose_lessons(summary, [SHOUT])
            self.assertEqual(learn.apply_lessons(lessons_file, lessons), [SHOUT.lesson])
            self.assertEqual(learn.apply_lessons(lessons_file, lessons), [])
            self.assertIn(SHOUT.lesson, learn.instructions_with_lessons("Base.", lessons_file))

    def test_rare_failures_are_ignored(self):
        summary = {"runs": 10, "first_attempt_failures": {"uppercase": 1}}
        self.assertEqual(learn.propose_lessons(summary, [SHOUT]), [])


if __name__ == "__main__":
    unittest.main()
