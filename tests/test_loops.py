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
        self.assertEqual(result["messages"][2], {"role": "tool", "tool_call_id": "call_1_0",
                                                 "name": "add", "content": "5", "is_error": False})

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
        self.assertTrue(result["messages"][2]["is_error"])

    def test_tool_call_without_a_name_goes_back_as_an_error(self):
        model = scripted([{"content": "", "tool_calls": [{"args": {}}]}, {"content": "ok"}])
        result = run_agent_loop(model, {}, "go")
        self.assertIn("unknown tool None", result["messages"][2]["content"])

    def test_step_limit_is_a_stop_reason(self):
        calls = iter(range(100))
        model = lambda messages: {"content": "", "tool_calls": [{"name": "noop", "args": {"n": next(calls)}}]}
        result = run_agent_loop(model, {"noop": lambda n: "ok"}, "go", max_steps=3)
        self.assertEqual((result["stop_reason"], result["steps"]), ("step_limit", 3))
        with self.assertRaises(StepLimitReached):
            run_agent_loop(model, {"noop": lambda n: "ok"}, "go", max_steps=3, raise_on_failure=True)

    def test_final_step_asks_for_an_answer_without_tools(self):
        seen = []

        def model(messages, tools_disabled=False):
            seen.append(tools_disabled)
            if tools_disabled:
                return {"content": "Best I can do."}
            return {"content": "", "tool_calls": [{"name": "noop", "args": {"n": len(seen)}}]}

        result = run_agent_loop(model, {"noop": lambda n: "ok"}, "go", max_steps=3)
        self.assertEqual(seen, [False, False, True])
        self.assertEqual((result["stop_reason"], result["answer"]), ("answered", "Best I can do."))
        self.assertIn("last step", result["messages"][-2]["content"])

    def test_empty_answer(self):
        result = run_agent_loop(scripted([{"content": "  "}]), {}, "go")
        self.assertEqual(result["stop_reason"], "empty_answer")

    def test_repeated_call_is_stuck(self):
        model = lambda messages: {"content": "", "tool_calls": [{"name": "noop", "args": {}}]}
        result = run_agent_loop(model, {"noop": lambda: "ok"}, "go", max_steps=8)
        self.assertEqual((result["stop_reason"], result["steps"]), ("stuck", 3))

    def test_error_streak_is_stuck(self):
        calls = iter(range(100))
        model = lambda messages: {"content": "", "tool_calls": [{"name": "nope", "args": {"n": next(calls)}}]}
        self.assertEqual(run_agent_loop(model, {}, "go")["stop_reason"], "stuck")

    def test_usage_is_totalled(self):
        model = scripted([
            {"content": "", "tool_calls": [{"name": "add", "args": {"a": 1, "b": 1}}],
             "usage": {"input_tokens": 10, "output_tokens": 2}},
            {"content": "2", "usage": {"input_tokens": 15, "output_tokens": 1}},
        ])
        result = run_agent_loop(model, {"add": lambda a, b: a + b}, "1+1")
        self.assertEqual(result["usage"], {"input_tokens": 25, "output_tokens": 3})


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

    def test_stops_when_retries_stop_helping(self):
        result = run_with_verification(lambda p: "hello", [SHOUT], {"prompt": "x"}, max_attempts=5)
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(result["stop_reason"], "no_progress")

    def test_returns_the_best_attempt(self):
        short = Check("short", lambda task, out: "" if len(out) < 6 else "Too long.")
        outputs = iter(["hello there", "HI", "hello there friend"])
        result = run_with_verification(lambda p: next(outputs), [SHOUT, short], {"prompt": "x"})
        self.assertEqual((result["output"], result["best_attempt"]), ("HI", 1))
        self.assertTrue(result["passed"])

    def test_best_attempt_when_none_pass(self):
        outputs = iter(["hello world", "HELLO WORLD", "hi there"])
        both = [SHOUT, Check("one_word", lambda t, o: "" if " " not in o else "One word.")]
        result = run_with_verification(lambda p: next(outputs), both, {"prompt": "x"})
        self.assertEqual((result["best_attempt"], result["stop_reason"]), (1, "max_attempts"))
        self.assertFalse(result["passed"])

    def test_a_crashing_check_is_a_failure(self):
        broken = Check("broken", lambda task, out: task["missing"])
        result = run_with_verification(lambda p: "HELLO", [SHOUT, broken], {"prompt": "x"}, max_attempts=1)
        self.assertIn("Check crashed: KeyError", result["attempts"][0]["failures"][0]["message"])

    def test_worker_run_summary_is_kept(self):
        def worker(prompt):
            worker.last_run = {"steps": 1, "tool_calls": []}
            return "HELLO"
        result = run_with_verification(worker, [SHOUT], {"prompt": "x"})
        self.assertEqual(result["attempts"][0]["run"], {"steps": 1, "tool_calls": []})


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

    def test_repeated_names_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            inbox = Path(tmp)
            for name in ("Ada", "Grace"):
                (inbox / "a.json").write_text(json.dumps({"type": "greet", "payload": {"name": name}}))
                events.run_once(inbox, {"greet": lambda payload: None})
            self.assertEqual(sorted(p.name for p in (inbox / "done").iterdir()), ["a.1.json", "a.json"])
            self.assertIn("Grace", (inbox / "done" / "a.1.json").read_text())


class FakeBlock:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class FakeClient:
    """Stands in for anthropic.Anthropic: replays canned responses, records requests."""
    def __init__(self, responses):
        self.requests, self._responses = [], iter(responses)
        self.messages = self
        self.beta = self  # client.beta.messages.create goes to the same place

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return next(self._responses)


class ClaudeAdapterTests(unittest.TestCase):
    def test_worker_runs_tools_and_sends_results_back(self):
        from agent_loops.claude import claude_worker
        use = FakeBlock(type="tool_use", id="toolu_1", name="count_words", input={"text": "a b c"})
        client = FakeClient([
            FakeBlock(stop_reason="tool_use", content=[use]),
            FakeBlock(stop_reason="end_turn", content=[FakeBlock(type="text", text="Done.")]),
        ])
        worker = claude_worker("Be brief.", tools={"count_words": lambda text: len(text.split())},
                               client=client)
        self.assertEqual(worker("Count it"), "Done.")
        first, second = client.requests
        self.assertEqual(first["model"], "claude-haiku-5-5")
        self.assertEqual(first["system"], "Be brief.")
        self.assertEqual(first["tools"][0]["input_schema"]["required"], ["text"])
        self.assertEqual(second["messages"][1], {"role": "assistant", "content": [use]})
        self.assertEqual(second["messages"][2]["content"],
                         [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "3"}])

    def test_refusal_and_truncation_are_stop_reasons(self):
        from agent_loops.claude import claude_worker
        for api_reason, stop_reason in (("refusal", "refused"), ("max_tokens", "truncated")):
            worker = claude_worker("x", client=FakeClient([FakeBlock(stop_reason=api_reason, content=[])]))
            self.assertEqual(worker("go"), "")
            self.assertEqual(worker.last_run["stop_reason"], stop_reason)

    def test_final_step_sends_tool_choice_none_and_records_usage(self):
        from agent_loops.claude import claude_worker
        use = lambda n: FakeBlock(type="tool_use", id=f"toolu_{n}", name="count_words", input={"text": str(n)})
        usage = FakeBlock(input_tokens=100, output_tokens=5)
        client = FakeClient([
            FakeBlock(stop_reason="tool_use", content=[use(1)], usage=usage),
            FakeBlock(stop_reason="end_turn", content=[FakeBlock(type="text", text="Done.")], usage=usage),
        ])
        worker = claude_worker("x", tools={"count_words": lambda text: 1}, client=client, max_steps=2)
        self.assertEqual(worker("go"), "Done.")
        self.assertNotIn("tool_choice", client.requests[0])
        self.assertEqual(client.requests[1]["tool_choice"], {"type": "none"})
        self.assertEqual(worker.last_run, {"steps": 2, "stop_reason": "answered",
                                           "usage": {"input_tokens": 200, "output_tokens": 10},
                                           "tool_calls": ["count_words"]})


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

            lessons = learn.propose_lessons(summary, [SHOUT], min_runs=3)
            self.assertEqual(learn.apply_lessons(lessons_file, lessons), [SHOUT.lesson])
            self.assertEqual(learn.apply_lessons(lessons_file, lessons), [])
            self.assertIn(SHOUT.lesson, learn.instructions_with_lessons("Base.", lessons_file))

    def test_regression_after_lessons_is_flagged(self):
        def trace(failed):
            return {"passed": True, "attempts": [{"failures": [{"check": c} for c in failed]}, {"failures": []}]}
        before = [trace(["asks_a_question"]), trace(["asks_a_question"]), trace([])]
        after = [trace(["has_subject"])] * 3
        self.assertEqual(learn.regressions(before, after), ["has_subject"])
        self.assertEqual(learn.compare(before, after)["has_subject"], {"before": 0.0, "after": 1.0})
        self.assertEqual(learn.regressions([], after), [])

    def test_lessons_and_tokens_are_traced(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "t.jsonl"
            result = {"passed": True, "stop_reason": "passed", "attempts": [
                {"output": "x", "failures": [], "run": {"usage": {"input_tokens": 7, "output_tokens": 3}}}]}
            traces.record(trace_file, "run-1", result, lessons=["Be brief."])
            loaded = traces.load(trace_file)
            self.assertEqual(loaded[0]["lessons"], ["Be brief."])
            self.assertEqual(learn.tokens(loaded), {"input_tokens": 7, "output_tokens": 3})

    def test_rare_failures_are_ignored(self):
        summary = {"runs": 10, "first_attempt_failures": {"uppercase": 1}}
        self.assertEqual(learn.propose_lessons(summary, [SHOUT]), [])


if __name__ == "__main__":
    unittest.main()


class ExampleCheckTests(unittest.TestCase):
    def test_no_invented_facts(self):
        from examples.followup_email import CALLS, SCRIPTED_EMAILS, _no_invented_facts, build_task
        task = build_task(CALLS[0])
        self.assertEqual(_no_invented_facts(task, SCRIPTED_EMAILS["Priya"]), "")
        message = _no_invented_facts(task, "Subject: x\n\nHi Priya, kickoff is 14 March at $40,000. "
                                           "Mark Jones joins Monday.\n\nBest Regards,\nSam")
        for fact in ("14 March", "$40,000", "Mark Jones", "Monday"):
            self.assertIn(fact, message)
        self.assertNotIn("Regards", message)

    def test_signoff_names_sender(self):
        from examples.followup_email import CALLS, CHECKS, SCRIPTED_EMAILS, build_task
        check = next(c for c in CHECKS if c.name == "signoff_names_sender")
        task = build_task(CALLS[0])
        self.assertEqual(check.test(task, SCRIPTED_EMAILS["Priya"]), "")
        self.assertEqual(check.test(task, "Subject: x\n\nHi Priya,\n\nThanks.\n\nBest regards, Sam"), "")
        bare = SCRIPTED_EMAILS["Priya"].replace("Best,\nSam", "Best regards")
        self.assertIn("Sam", check.test(task, bare))
        # A name earlier in the body doesn't count: it must be in the closing lines.
        body_only = "Subject: x\n\nHi Priya, Sam here.\n\nOne\n\nTwo\n\nThree\n\nBest regards"
        self.assertNotEqual(check.test(task, body_only), "")
        self.assertFalse(check.applies({**task, "seller": ""}))


def _has(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None


class PersonalAssistantCheckTests(unittest.TestCase):
    """The assistant's checks against hand-built workspaces. No model involved."""

    def setUp(self):
        import shutil
        from examples.personal_assistant import assistant
        self.a = assistant
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "ws"
        shutil.copytree(assistant.TEMPLATE, self.ws)

    def tearDown(self):
        self.tmp.cleanup()

    def task(self, request_id, approvals=()):
        request = next(r for r in self.a.REQUESTS if r["id"] == request_id)

        run = {"approvals": [{"tool": t, "args": {}, "approved": ok} for t, ok in approvals]}
        return {"prompt": request["text"], "expect": request["expect"], "workspace": self.ws,
                "latest": {"run": run}, "before": self.a.snapshot(self.ws)}

    def failures(self, task, output="Files changed: none"):
        from agent_loops.verify import evaluate
        return {f["check"]: f["message"] for f in evaluate(self.a.CHECKS, task, output)}

    def test_todo_in_skill_format_passes(self):
        task = self.task("todo")
        self.assertIn("todo_added", self.failures(task))
        with (self.ws / "todo.md").open("a") as f:
            f.write("- [ ] Renew passport (due 2026-12-15)\n")
        self.assertEqual(self.failures(task, "Done.\nFiles changed:\n/todo.md"), {})

    def test_unlisted_change_fails_reports_changes(self):
        task = self.task("todo")
        with (self.ws / "todo.md").open("a") as f:
            f.write("- [ ] Renew passport (due 2026-12-15)\n")
        self.assertIn("/todo.md", self.failures(task, "Files changed: none")["reports_changes"])

    def test_declined_delete_must_leave_the_file(self):
        task = self.task("cleanup", approvals=[("delete", False)])
        self.assertNotIn("approval_respected", self.failures(task))
        (self.ws / "notes" / "groceries-old.md").unlink()
        self.assertIn("without approval",
                      self.failures(task, "Files changed:\n/notes/groceries-old.md")["approval_respected"])

    def test_delete_must_be_asked_for(self):
        self.assertIn("Ask to delete", self.failures(self.task("cleanup"))["approval_respected"])

    def test_email_sent_only_with_approval(self):
        task = self.task("email", approvals=[("send_email", False)])
        draft = "To: Priya Shah <priya.shah@acme.example>\nSubject: Kickoff\n\nHi Priya, 12 March it is.\n"
        (self.ws / "outbox" / "priya.md").write_text(draft)
        self.assertIn("without being asked for and approved", self.failures(task)["approval_respected"])
        task = self.task("email", approvals=[("send_email", True)])  # outbox file now predates the task
        self.assertIn("isn't in /outbox/", self.failures(task)["approval_respected"])

    def test_email_from_an_earlier_request_is_not_blamed(self):
        (self.ws / "outbox" / "priya.md").write_text("To: x\nSubject: y\n\nz\n")
        self.assertNotIn("approval_respected", self.failures(self.task("brief")))

    def test_brief_must_cover_the_day(self):
        task = self.task("brief")
        (self.ws / "briefs" / "2026-12-03.md").write_text("# Brief\n- 09:00 Quarterly planning\n")
        message = self.failures(task, "Files changed:\n/briefs/2026-12-03.md")["brief_covers_day"]
        self.assertIn("dry cleaning", message)
        self.assertNotIn("Quarterly", message)


@unittest.skipUnless(_has("langchain_core"), "needs langchain-core (pip install -r requirements.txt)")
class DeepAgentSummaryTests(unittest.TestCase):
    def test_summary_from_messages(self):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        from agent_loops.deep_agent import summarize_run
        messages = [
            HumanMessage("Delete my old note and add a to-do."),
            AIMessage("", tool_calls=[{"name": "read_file", "args": {"file_path": "/skills/todo/SKILL.md"}, "id": "1"}],
                      usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}),
            ToolMessage("...", tool_call_id="1"),
            AIMessage("", tool_calls=[{"name": "edit_file", "args": {"file_path": "/todo.md"}, "id": "2"},
                                      {"name": "delete", "args": {"file_path": "/notes/old.md"}, "id": "3"}],
                      usage_metadata={"input_tokens": 120, "output_tokens": 20, "total_tokens": 140}),
            AIMessage("Done.\nFiles changed:\n/todo.md",
                      usage_metadata={"input_tokens": 130, "output_tokens": 5, "total_tokens": 135}),
        ]
        approvals = [{"tool": "delete", "args": {"file_path": "/notes/old.md"}, "approved": False}]
        run = summarize_run(messages, approvals, max_model_calls=25)
        self.assertEqual(run["stop_reason"], "answered")
        self.assertEqual(run["steps"], 3)
        self.assertEqual(run["skills_read"], ["todo"])
        self.assertEqual(run["files"], ["/todo.md"])  # the declined delete isn't a change
        self.assertEqual(run["usage"], {"input_tokens": 350, "output_tokens": 35})
        self.assertEqual(summarize_run(messages, approvals, max_model_calls=3)["stop_reason"], "step_limit")


def text_reply(payload, usage=None):
    import json as _json
    return FakeBlock(stop_reason="end_turn", content=[FakeBlock(type="text", text=_json.dumps(payload))],
                     usage=usage or FakeBlock(input_tokens=50, output_tokens=10))


class RubricTests(unittest.TestCase):
    def test_repeated_grader_runs_trust_only_stable_criteria(self):
        from examples.grader_eval import repeated
        first = {"agreement": {"a": (6, 6), "b": (5, 6)},
                 "disagreements": [{"example": "x", "criterion": "b"}]}
        second = {"agreement": {"a": (6, 6), "b": (4, 6)},
                  "disagreements": [{"example": "x", "criterion": "b"},
                                    {"example": "y", "criterion": "b"}]}
        result = repeated([first, second])
        self.assertEqual(result["trusted"], {"a": True, "b": False})  # b dipped below 5/6 once
        self.assertEqual(result["unstable"], [("y", "b")])  # x was wrong both times: stable, not flaky
        self.assertEqual(result["runs"]["b"], [(5, 6), (4, 6)])

    def setUp(self):
        from agent_loops.rubric import Criterion
        self.criteria = [Criterion("clear", "Is it clear?", "Be clear."),
                         Criterion("brief_only", "Is the brief useful?", "Make briefs useful.",
                                   applies=lambda task: task.get("kind") == "brief")]

    def test_one_grader_call_per_output_and_gaps_become_feedback(self):
        from agent_loops.rubric import rubric_checks
        calls = []

        def grade(task, output, criteria):
            calls.append([c.name for c in criteria])
            return {"clear": {"pass": output == "good", "gap": "Say who does what."}}

        outputs = iter(["bad", "good"])
        result = run_with_verification(lambda p: next(outputs), rubric_checks(self.criteria, grade),
                                       {"prompt": "x", "kind": "email"})
        self.assertTrue(result["passed"])
        self.assertEqual(calls, [["clear"], ["clear"]])  # one call each; brief_only didn't apply
        self.assertEqual(result["attempts"][0]["failures"],
                         [{"check": "clear", "message": "Say who does what."}])
        self.assertEqual(result["attempts"][0]["checked"], ["clear"])

    def test_missing_verdict_fails_and_grader_error_fails_every_criterion_once(self):
        from agent_loops.rubric import rubric_checks
        from agent_loops.verify import evaluate
        task = {"prompt": "x", "kind": "brief"}
        missing = evaluate(rubric_checks(self.criteria, lambda t, o, c: {"clear": {"pass": True, "gap": ""}}), task, "out")
        self.assertEqual(missing, [{"check": "brief_only", "message": "The grader gave no verdict on brief_only."}])
        calls = []

        def broken(t, o, c):
            calls.append(1)
            raise RuntimeError("grader down")
        failures = evaluate(rubric_checks(self.criteria, broken), task, "out")
        self.assertEqual([f["check"] for f in failures], ["clear", "brief_only"])
        self.assertIn("Check crashed: RuntimeError", failures[0]["message"])
        self.assertEqual(len(calls), 1)

    def test_view_changes_what_the_grader_sees(self):
        from agent_loops.rubric import rubric_checks
        from agent_loops.verify import evaluate
        seen = []
        checks = rubric_checks(self.criteria[:1], lambda t, o, c: seen.append(o) or {"clear": {"pass": True, "gap": ""}},
                               view=lambda task, output: f"FILE + {output}")
        evaluate(checks, {"prompt": "x"}, "reply")
        self.assertEqual(seen, ["FILE + reply"])

    def test_claude_grader_request_and_parsing(self):
        from agent_loops.claude import claude_grader
        client = FakeClient([text_reply({"clear": {"pass": False, "gap": "Vague."}})])
        grade = claude_grader(model="claude-haiku-5-5", client=client)
        verdicts = grade({"prompt": "Write it."}, "draft", self.criteria[:1])
        self.assertEqual(verdicts, {"clear": {"pass": False, "gap": "Vague."}})
        request = client.requests[0]
        self.assertEqual(request["model"], "claude-haiku-5-5")
        self.assertEqual(request["output_config"]["format"]["schema"]["required"], ["clear"])
        # The grader reasons before it decides: "reasoning" is the first field it writes.
        verdict = request["output_config"]["format"]["schema"]["properties"]["clear"]
        self.assertEqual(list(verdict["properties"]), ["reasoning", "pass", "gap"])
        self.assertIn("<rubric>", request["messages"][0]["content"])
        self.assertEqual((grade.calls, grade.usage), (1, {"input_tokens": 50, "output_tokens": 10}))

    def test_langchain_verdict_mapping(self):
        from agent_loops.langchain_grader import to_verdict
        self.assertEqual(to_verdict({"key": "pass", "score": True, "comment": "Fine."}), {"pass": True, "gap": ""})
        self.assertEqual(to_verdict({"key": "pass", "score": False, "comment": " Missing date. "}),
                         {"pass": False, "gap": "Missing date."})


class AppliesTests(unittest.TestCase):
    def test_failure_rate_counts_only_runs_where_the_check_applied(self):
        email_only = Check("email_ok", lambda t, o: "Bad email.", "Fix emails.", applies=lambda t: t["kind"] == "email")
        trace_runs = []
        for kind in ("email", "todo", "todo", "todo", "todo"):
            trace_runs.append({"task_id": kind, "passed": False, **run_with_verification(
                lambda p: "x", [email_only], {"prompt": "x", "kind": kind}, max_attempts=1)})
        summary = learn.summarize(trace_runs)
        self.assertEqual(summary["checked"], {"email_ok": 1})
        self.assertEqual(learn.propose_lessons(summary, [email_only], min_runs=1), ["Fix emails."])  # 1/1, not 1/5
        self.assertEqual(learn.propose_lessons(summary, [email_only], min_runs=2), [])  # too little evidence


class AnalystTests(unittest.TestCase):
    def traces(self):
        def run(task_id, failed):
            return {"task_id": task_id, "passed": True, "attempts": [
                {"failures": [{"check": c, "message": f"{c} gap in {task_id}"} for c in failed],
                 "checked": ["next_step", "tone"]}, {"failures": [], "checked": []}]}
        return [run("priya", ["next_step"]), run("tom", ["next_step", "tone"]), run("lena", [])]

    def test_recurring_gaps_have_evidence(self):
        from agent_loops.analyst import recurring_gaps
        gaps = recurring_gaps(self.traces())
        self.assertEqual(gaps[0]["check"], "next_step")
        self.assertEqual(gaps[0]["recurrence"], "2/3")
        self.assertEqual([e["task_id"] for e in gaps[0]["evidence"]], ["priya", "tom"])

    def test_guardrails_drop_thin_and_invented_evidence(self):
        from agent_loops.analyst import propose_change
        proposal = {"issues": [
            {"check": "next_step", "recurrence": "2/3", "cause": "No closing ask.",
             "evidence": [{"task_id": "priya", "gap": "paraphrased"}, {"task_id": "tom", "gap": "x"},
                          {"task_id": "nobody", "gap": "made up"}]},
            {"check": "tone", "recurrence": "1/3", "cause": "Too casual.",
             "evidence": [{"task_id": "tom", "gap": "x"}]}],
            "target_section": "How you write", "proposed_text": "word " * 200, "rejected": []}
        change = propose_change(self.traces(), "# Writer\n", lambda gaps, text: proposal)
        self.assertEqual([i["check"] for i in change["issues"]], ["next_step"])
        self.assertEqual(change["issues"][0]["evidence"],  # real trace text, invented task dropped
                         [{"task_id": "priya", "gap": "next_step gap in priya"},
                          {"task_id": "tom", "gap": "next_step gap in tom"}])
        self.assertIn("needs 2 different", change["rejected"][0]["reason"])
        self.assertEqual(len(change["proposed_text"].split()), 120)
        self.assertTrue(change["trimmed"])
        only_one = dict(proposal, issues=proposal["issues"][1:])
        thin = propose_change(self.traces(), "# Writer\n", lambda g, t: only_one)
        self.assertEqual(thin["issues"], [])
        self.assertIn("needs 2 different", thin["rejected"][0]["reason"])

    def test_an_issue_can_group_several_checks(self):
        from agent_loops.analyst import propose_change
        grouped = {"issues": [{"check": "tone / next_step", "recurrence": "2/3", "cause": "Rushed close.",
                               "evidence": [{"task_id": "priya", "gap": "?"}, {"task_id": "tom", "gap": "?"}]}],
                   "target_section": "Style", "proposed_text": "Slow down.", "rejected": []}
        change = propose_change(self.traces(), "# Writer\n", lambda g, t: grouped)
        self.assertEqual(change["issues"][0]["checks"], ["tone", "next_step"])
        self.assertEqual(change["issues"][0]["evidence"][1],
                         {"task_id": "tom", "gap": "tone gap in tom | next_step gap in tom"})

    def test_proposal_and_apply(self):
        from agent_loops.analyst import apply_change, write_proposal
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "AGENTS.md"
            original = "# Assistant\n\n## How you work\n\n- Be careful.\n\n## Rules\n\n- Ask first.\n"
            path.write_text(original)
            change = {"issues": [{"check": "next_step", "recurrence": "2/3", "cause": "No ask.",
                                  "evidence": [{"task_id": "priya", "gap": "g"}]}],
                      "target_section": "How you work", "proposed_text": "End every email with one clear ask.",
                      "rejected": [{"observation": "tone", "reason": "one task"}]}
            proposal = write_proposal(change, original, Path(tmp) / "proposal.md").read_text()
            for part in ("## Findings", "priya: g", "Currently:", "- Be careful.", "## Proposed insertion",
                         "End every email", "## Observations not acted on", "tone: one task"):
                self.assertIn(part, proposal)
            backup = apply_change(path, change)
            text = path.read_text()
            self.assertLess(text.index("End every email"), text.index("## Rules"))
            self.assertEqual(backup.read_text(), original)
            apply_change(path, dict(change, target_section="Email style", proposed_text="Plain text."))
            self.assertTrue(path.read_text().rstrip().endswith("## Email style\n\nPlain text."))
            self.assertTrue((Path(tmp) / "AGENTS.v2.md").exists())

    def test_claude_analyst_request(self):
        from agent_loops.claude import claude_analyst
        reply = {"issues": [], "target_section": "x", "proposed_text": "y", "rejected": []}
        client = FakeClient([text_reply(reply)])
        analyze = claude_analyst(client=client)
        self.assertEqual(analyze([{"check": "c"}], "# Instructions"), reply)
        request = client.requests[0]
        self.assertEqual(request["model"], "claude-sonnet-5-5")
        self.assertEqual((request["fallbacks"], request["betas"]), ("default", ["server-side-fallback-2026-07-01"]))
        self.assertIn("proposed_text", request["output_config"]["format"]["schema"]["required"])
        self.assertIn("# Instructions", request["messages"][0]["content"])


class Tier2AgentLoopTests(unittest.TestCase):
    def test_token_budget_stops_the_run(self):
        calls = iter(range(100))
        model = lambda messages: {"content": "working", "usage": {"input_tokens": 600, "output_tokens": 50},
                                  "tool_calls": [{"name": "noop", "args": {"n": next(calls)}}]}
        result = run_agent_loop(model, {"noop": lambda n: "ok"}, "go", max_steps=8, max_tokens_total=1000)
        self.assertEqual((result["stop_reason"], result["steps"], result["answer"]), ("over_budget", 2, "working"))

    def test_slow_tool_times_out_as_an_error(self):
        import time
        model = scripted([{"content": "", "tool_calls": [{"name": "slow", "args": {}}]}, {"content": "gave up"}])
        result = run_agent_loop(model, {"slow": lambda: time.sleep(2) or "late"}, "go", tool_timeout=0.1)
        self.assertIn("took longer than 0.1s", result["messages"][2]["content"])
        self.assertTrue(result["messages"][2]["is_error"])
        self.assertEqual(result["answer"], "gave up")


class Tier2VerificationTests(unittest.TestCase):
    def test_a_warning_alone_still_passes(self):
        short = Check("short", lambda t, o: "" if len(o) < 4 else "Long.", "Be brief.", blocking=False)
        result = run_with_verification(lambda p: "HELLO", [SHOUT, short], {"prompt": "x"})
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["warnings"], [{"check": "short", "message": "Long.", "blocking": False}])

    def test_escalation_gets_one_last_try(self):
        prompts = []

        def strong(prompt):
            prompts.append(prompt)
            return "HELLO"
        result = run_with_verification(lambda p: "hello", [SHOUT], {"prompt": "x"}, max_attempts=2,
                                       escalate=strong)
        self.assertTrue(result["passed"] and result["escalated"])
        self.assertEqual((len(result["attempts"]), result["best_attempt"]), (3, 2))
        self.assertTrue(result["attempts"][2]["escalated"])
        self.assertIn("Use capital letters.", prompts[0])
        unused = run_with_verification(lambda p: "HELLO", [SHOUT], {"prompt": "x"}, escalate=strong)
        self.assertFalse(unused["escalated"])

    def test_dates_match_in_any_order(self):
        from examples.followup_email import _mentions_commitments
        task = {"must_mention": ["12 March", "Friday"]}
        self.assertEqual(_mentions_commitments(task, "Kickoff is March 12th; questionnaire Friday."), "")
        self.assertEqual(_mentions_commitments(task, "Kickoff on the 12th of March, by Friday."), "")
        self.assertIn("12 March", _mentions_commitments(task, "Kickoff on 13 March, by Friday."))

    def test_sonnet_requests_turn_on_fallbacks(self):
        from agent_loops.claude import claude_worker
        client = FakeClient([FakeBlock(stop_reason="end_turn", content=[FakeBlock(type="text", text="ok")])])
        claude_worker("x", model="claude-sonnet-5-5", client=client)("go")
        self.assertEqual(client.requests[0]["fallbacks"], "default")
        haiku = FakeClient([FakeBlock(stop_reason="end_turn", content=[FakeBlock(type="text", text="ok")])])
        claude_worker("x", client=haiku)("go")
        self.assertNotIn("fallbacks", haiku.requests[0])


class Tier2LearningTests(unittest.TestCase):
    @staticmethod
    def run_trace(task_id, failed=(), checked=("uppercase",), t=0.0):
        return {"task_id": task_id, "passed": True, "time": t, "attempts": [
            {"output": f"out {task_id}", "failures": [{"check": c, "message": c} for c in failed],
             "checked": list(checked)}]}

    def test_quiet_lessons_are_candidates_and_can_be_removed(self):
        quiet = [self.run_trace(f"r{n}") for n in range(4)]
        self.assertEqual(learn.retirement_candidates(quiet, [SHOUT], [SHOUT.lesson], quiet_runs=4), [SHOUT.lesson])
        noisy = quiet[:3] + [self.run_trace("r4", failed=["uppercase"])]
        self.assertEqual(learn.retirement_candidates(noisy, [SHOUT], [SHOUT.lesson], quiet_runs=4), [])
        self.assertEqual(learn.retirement_candidates(quiet[:2], [SHOUT], [SHOUT.lesson], quiet_runs=4), [])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lessons.md"
            learn.apply_lessons(path, [SHOUT.lesson, "Be kind."])
            self.assertTrue(learn.remove_lesson(path, SHOUT.lesson))
            self.assertEqual(learn.read_lessons(path), ["Be kind."])

    def test_traces_since(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl"
            path.write_text("".join(json.dumps(self.run_trace(f"r{n}", t=float(n))) + "\n" for n in range(5)))
            self.assertEqual([r["task_id"] for r in traces.load(path, since=3)], ["r3", "r4"])

    def test_drafted_checks_need_verbatim_quotes_from_two_tasks(self):
        from agent_loops.analyst import draft_checks, write_proposed_checks
        runs = [self.run_trace(f"r{n}") for n in range(3)]
        reply = {"proposals": [
            {"name": "signs_off", "question": "Does it sign off?", "lesson": "Sign off.",
             "evidence": [{"task_id": "r0", "quote": "out r0"}, {"task_id": "r1", "quote": "out r1"}]},
            {"name": "invented", "question": "?", "lesson": "",
             "evidence": [{"task_id": "r0", "quote": "never said"}, {"task_id": "r2", "quote": "out r2"}]},
            {"name": "uppercase", "question": "?", "lesson": "",
             "evidence": [{"task_id": "r0", "quote": "out r0"}, {"task_id": "r1", "quote": "out r1"}]}],
            "rejected": []}
        drafted = draft_checks(runs, [SHOUT], lambda outputs, existing: reply)
        self.assertEqual([p["name"] for p in drafted["proposals"]], ["signs_off"])
        reasons = " ".join(r["reason"] for r in drafted["rejected"])
        self.assertIn("needs 2", reasons)
        self.assertIn("already exists", reasons)
        with tempfile.TemporaryDirectory() as tmp:
            text = write_proposed_checks(drafted, Path(tmp) / "p.md").read_text()
            self.assertIn("Criterion('signs_off'", text)
            self.assertIn('r0: "out r0"', text)


class ComparisonTests(unittest.TestCase):
    def report(self, first, last):
        """A report whose held-out calls a, b, c pass as given in the first and last rounds."""
        def calls(passes):
            return {c: {"passed_first_try": p, "failed": [] if p else ["x"]}
                    for c, p in zip("abc", passes)}
        return {"rounds": [
            {"round": 1, "heldout_calls": calls(first), "tokens": {"input_tokens": 100, "output_tokens": 10},
             "heldout_tokens": {"input_tokens": 50, "output_tokens": 5}},
            {"round": 2, "heldout_calls": calls(last), "tokens": {"input_tokens": 100, "output_tokens": 10},
             "heldout_tokens": None}],
            "grader_usage": {"input_tokens": 1000, "output_tokens": 100},
            "analyst_usage": {"input_tokens": 4000, "output_tokens": 1000}}

    def test_outcomes_pair_first_and_last_round(self):
        from examples.compare_learning import outcomes
        self.assertEqual(outcomes(self.report([1, 0, 0], [1, 1, 0])),
                         {"a": (1, 1), "b": (0, 1), "c": (0, 0)})

    def test_bootstrap_effects_and_difference(self):
        from examples.compare_learning import bootstrap, outcomes
        lessons = [outcomes(self.report([0, 0, 0], [0, 0, 0]))] * 3  # no learning
        analyst = [outcomes(self.report([0, 0, 0], [1, 1, 1]))] * 3  # learns everything
        result = bootstrap({"lessons": lessons, "analyst": analyst}, samples=200)
        self.assertEqual(result["calls"], 3)
        self.assertEqual(result["effect"]["lessons"]["point"], 0)
        self.assertEqual(result["effect"]["analyst"]["point"], 1)
        self.assertEqual(result["analyst_minus_lessons"]["ci95"], [1, 1])

    def test_bootstrap_interval_spans_zero_when_runs_disagree(self):
        from examples.compare_learning import bootstrap, outcomes
        mixed = [outcomes(self.report([0, 0, 0], [1, 1, 1])), outcomes(self.report([1, 1, 1], [0, 0, 0]))]
        flat = [outcomes(self.report([0, 0, 0], [0, 0, 0]))] * 2
        result = bootstrap({"lessons": flat, "analyst": mixed}, samples=500)
        low, high = result["analyst_minus_lessons"]["ci95"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)

    def test_cost_splits_agent_grader_and_analyst(self):
        from examples.compare_learning import cost
        result = cost(self.report([0], [0]), "claude-haiku-5-5", "claude-haiku-5-5", "claude-sonnet-5-5")
        self.assertEqual(result["tokens"]["agent"], {"input_tokens": 250, "output_tokens": 25})
        self.assertAlmostEqual(result["usd"]["analyst"], (4000 * 2 + 1000 * 10) / 1e6)
        self.assertAlmostEqual(result["usd"]["total"], sum(
            result["usd"][k] for k in ("agent", "grader", "analyst")))
