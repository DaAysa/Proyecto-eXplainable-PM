import copy
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit.runtime.scriptrunner_utils.script_requests import RerunData
from streamlit.testing.v1 import AppTest

from promoai.agents.analyst import AnalystAgent
from promoai.agents.contracts import EngineerResult
from promoai.agents.evidence_checker import EvidenceCheckerAgent
from promoai.agents.evidence_replay import load_evidence_session
from promoai.agents.verifier import VerifierAgent
from promoai.agents.workflow import PMaxWorkflow
from promoai.general_utils.llm_connection import LLMConnection


TOGGLE_KEY = "pmax_manual_analyst_checkpoint_enabled"
PENDING_KEY = "pmax_pending_analyst_checkpoint"
CONTINUE = "Continuar con las verificaciones"
QUESTION = "How many events are in the log?"
ORIGINAL_ANSWER = "There are 6173 events."
EDITED_ANSWER = "There are 5173 events."
CONTEXT = "The count includes every recorded activity."


class AnalystCheckpointTests(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        self.session_dir = Path(resources.enter_context(tempfile.TemporaryDirectory()))
        self.event_log = pd.DataFrame(
            {"case:concept:name": ["1"] * 6173, "concept:name": ["Start"] * 6173}
        )
        self.artifact = self.session_dir / "event_count.csv"
        self.artifact.write_text("events\n6173\n", encoding="utf-8")
        self.credentials = LLMConnection("unused", "unused", "unused", {})
        self.calls = []
        self.verifier_requests = []
        self.evidence_plans = []
        self.evidence_assessments = []
        self.answer_under_review = ORIGINAL_ANSWER
        self.rerun_during_verification = False
        resources.enter_context(patch.dict(os.environ, {"PMAX_DEV_LOG_PATH": ""}))
        resources.enter_context(patch("pmax.__file__", str(self.session_dir / "pmax.py")))
        resources.enter_context(patch("pmax.disk_cleanup"))
        resources.enter_context(
            patch(
                "pmax.persist_uploaded_event_log",
                return_value=(str(self.session_dir), "input.csv", self.event_log),
            )
        )
        resources.enter_context(patch("pmax.PMaxWorkflow", side_effect=self.make_workflow))

    def make_workflow(self, credentials):
        return PMaxWorkflow(
            credentials,
            engineer=SimpleNamespace(execute=self.engineer),
            analyst=AnalystAgent(credentials, result_generator=self.analyst),
            verifier=VerifierAgent(credentials, response_generator=self.verifier),
            evidence_checker=EvidenceCheckerAgent(credentials, response_generator=self.checker),
        )

    def engineer(self, state, progress_callback):
        self.calls.append("engineer")
        state.update_artifacts(str(self.artifact), "Event count", "events\n6173")
        state.add_context(CONTEXT)
        return EngineerResult(state["event_log"], "final_event_log = api.event_log", [])

    def analyst(self, messages, **kwargs):
        self.calls.append("analyst")
        report = [
            {"type": "text", "content": ORIGINAL_ANSWER, "label": "Count"},
            {"type": "artifact", "content": "artifact_0", "label": "Event count"},
            {"type": "text", "content": "See the table."},
        ]
        return f"final_report = {report!r}", report, messages

    def verifier(self, messages, **kwargs):
        self.calls.append("verifier")
        self.verifier_requests.append(messages[-1]["content"])
        if self.rerun_during_verification:
            get_script_run_ctx().script_requests.request_rerun(RerunData())
        return json.dumps({
            "answers_question": True, "explanation": "The response gives a count.",
            "missing_aspects": [],
        })

    def checker(self, messages, **kwargs):
        request = json.loads(messages[-1]["content"])
        if "source_catalog" in request:
            self.calls.append("evidence_checker")
            self.evidence_plans.append(request)
            return json.dumps({
                "parts": [{
                    "id": "p", "question": request["question"], "data_types": ["frequency"],
                    "source_ids": ["q1/artifact_0", "q1/context_0", "q1/log_abstraction"],
                }],
                "claims": [{
                    "id": "c", "part_id": "p", "kind": "fact",
                    "text": self.answer_under_review,
                    "claimed_value": self.answer_under_review.split()[2],
                }],
            })
        self.evidence_assessments.append(request)
        status = "contradicted" if self.answer_under_review == EDITED_ANSWER else "supported"
        return json.dumps({
            "claims": [{
                "id": "c", "status": status, "explanation": "The table lists 6173 events.",
                "location": {
                    "source_id": "q1/artifact_0", "row": 1, "column": "events", "value": "6173",
                },
            }],
            "coverage": {"status": "answered", "explanation": "The report gives an event count."},
            "available_evidence": [],
        })

    def start_analysis(self, *, checkpoint=False, verify=True, check_evidence=True):
        app = AppTest.from_string(
            "import streamlit as st\n"
            "from pmax import run_page\n"
            "st.session_state.setdefault('resettable', False)\n"
            "run_page()",
            default_timeout=30,
        )
        app.session_state["llm_credentials"] = self.credentials
        app.run()
        self.assertFalse(app.exception)
        toggle = app.toggle(key=TOGGLE_KEY)
        self.assertEqual(toggle.label, "Enable manual Analyst response checkpoint")
        self.assertFalse(toggle.value)
        if checkpoint:
            toggle.set_value(True)
        app.toggle(key="pmax_response_validation_enabled").set_value(verify)
        app.toggle(key="pmax_evidence_check_enabled").set_value(check_evidence)
        app.file_uploader[0].upload("input.csv", b"events\n6173\n", "text/csv")
        next(button for button in app.button if button.label == "Start Analysis").click().run()
        self.refresh_after_transition(app)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.chat_input), 1)
        return app

    def continue_checks(self, app):
        next(button for button in app.button if button.label == CONTINUE).click().run()
        self.assertFalse(app.exception)

    def refresh_after_transition(self, app):
        # AppTest can retain deltas from both sides of st.rerun(). Refresh
        # without replaying widget values for elements that were removed.
        self.assertFalse(app.exception)
        app._run()

    def test_default_runs_original_flow_without_a_checkpoint(self):
        app = self.start_analysis()
        app.chat_input[0].set_value(QUESTION).run()

        self.assertFalse(app.exception)
        self.assertEqual(self.calls, ["engineer", "analyst", "verifier", "evidence_checker"])
        self.assertNotIn(PENDING_KEY, app.session_state)
        self.assertFalse(app.text_area)
        state = app.session_state["agent_state"]
        self.assertEqual(state["final_report"][0]["content"], ORIGINAL_ANSWER)
        self.assertTrue(state["response_verification"]["answers_question"])
        self.assertEqual(state["evidence_check"]["claims"][0]["status"], "supported")
        self.assertEqual(len(app.session_state["messages"]), 3)

    def test_edit_is_checked_once_against_original_evidence_and_follow_up_pauses(self):
        app = self.start_analysis(checkpoint=True)
        app.chat_input[0].set_value(QUESTION).run()
        self.refresh_after_transition(app)

        self.assertFalse(app.exception)
        self.assertEqual(self.calls, ["engineer", "analyst"])
        self.assertIn(PENDING_KEY, app.session_state)
        self.assertFalse(app.chat_input)
        self.assertEqual([widget.value for widget in app.text_area], [ORIGINAL_ANSWER, "See the table."])
        self.assertEqual(len(app.dataframe), 1)
        self.assertEqual(app.dataframe[0].value["events"].tolist(), [6173])
        self.assertEqual(len(app.session_state["messages"]), 2)

        state = app.session_state["agent_state"]
        original_report = copy.deepcopy(state["final_report"])
        evidence_keys = ("saved_artifacts", "analyst_evidence", "log_abstraction", "context", "messages_ana")
        evidence_before = {key: copy.deepcopy(state[key]) for key in evidence_keys}
        event_log_before = state["event_log"].copy(deep=True)
        artifact_before = self.artifact.read_bytes()

        app.text_area[0].set_value("   ")
        self.continue_checks(app)
        self.assertTrue(app.error)
        self.assertEqual(self.calls, ["engineer", "analyst"])
        self.assertEqual(state["final_report"], original_report)
        self.assertFalse(app.chat_input)

        app.text_area[0].set_value(EDITED_ANSWER).run()
        self.assertEqual(app.text_area[0].value, EDITED_ANSWER)
        self.assertEqual(self.calls, ["engineer", "analyst"])
        self.assertEqual(state["final_report"], original_report)
        self.answer_under_review = EDITED_ANSWER
        self.rerun_during_verification = True
        self.continue_checks(app)
        self.rerun_during_verification = False
        self.refresh_after_transition(app)

        self.assertEqual(self.calls, ["engineer", "analyst", "verifier", "evidence_checker"])
        self.assertNotIn(PENDING_KEY, app.session_state)
        self.assertFalse(app.text_area)
        self.assertEqual(len(app.chat_input), 1)
        expected_report = copy.deepcopy(original_report)
        expected_report[0]["content"] = EDITED_ANSWER
        self.assertEqual(state["final_report"], expected_report)
        for key in evidence_keys:
            self.assertEqual(state[key], evidence_before[key])
        pd.testing.assert_frame_equal(state["event_log"], event_log_before)
        self.assertEqual(self.artifact.read_bytes(), artifact_before)

        self.assertIn(f"ASSISTANT RESPONSE:\n{EDITED_ANSWER}\n", self.verifier_requests[0])
        self.assertNotIn(ORIGINAL_ANSWER, self.verifier_requests[0])
        self.assertIn(EDITED_ANSWER, self.evidence_plans[0]["report"])
        self.assertNotIn(ORIGINAL_ANSWER, self.evidence_plans[0]["report"])
        assessment = self.evidence_assessments[0]
        self.assertEqual(assessment["claims"][0]["claimed_value"], "5173")
        previews = {source["source_id"]: source["preview"] for source in assessment["evidence"]}
        self.assertEqual(previews["q1/artifact_0"], "events\n6173")
        self.assertIn("Total Events: 6173", previews["q1/log_abstraction"])
        self.assertEqual(previews["q1/context_0"], CONTEXT)
        self.assertTrue(state["response_verification"]["answers_question"])
        claim = state["evidence_check"]["claims"][0]
        self.assertEqual(claim["status"], "contradicted")
        self.assertEqual(claim["location"]["value"], "6173")
        self.assertEqual(claim["location"]["file_path"], str(self.artifact))

        messages = app.session_state["messages"]
        self.assertEqual(len(messages), 3)
        content = messages[-1]["content"]
        self.assertEqual(content[0]["content"], "final_event_log = api.event_log")
        self.assertEqual(content[1:4], expected_report)
        self.assertEqual([block["type"] for block in content[4:]], ["verification", "evidence_check"])
        report_path, = (self.session_dir / "reports").glob("*assistant_report_request_1.json")
        self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), original_report)

        app.run()
        self.assertEqual(len(app.session_state["messages"]), 3)
        self.assertEqual(self.calls, ["engineer", "analyst", "verifier", "evidence_checker"])
        follow_up = "Can you confirm the count?"
        app.chat_input[0].set_value(follow_up).run()
        self.refresh_after_transition(app)
        self.assertFalse(app.exception)
        self.assertEqual(self.calls[-2:], ["engineer", "analyst"])
        self.assertIn(PENDING_KEY, app.session_state)
        self.assertFalse(app.chat_input)
        self.assertEqual(app.text_area[0].value, ORIGINAL_ANSWER)
        self.answer_under_review = ORIGINAL_ANSWER
        self.continue_checks(app)
        self.assertEqual(self.calls, ["engineer", "analyst", "verifier", "evidence_checker"] * 2)
        self.assertEqual(self.evidence_plans[-1]["question"], follow_up)
        self.assertEqual(len(app.session_state["messages"]), 5)

    def test_checkpoint_preserves_independent_verification_options(self):
        app = self.start_analysis(checkpoint=True, verify=False)
        app.chat_input[0].set_value(QUESTION).run()
        self.continue_checks(app)

        self.assertEqual(self.calls, ["engineer", "analyst", "evidence_checker"])
        state = app.session_state["agent_state"]
        self.assertIsNone(state["response_verification"])
        self.assertEqual(state["evidence_check"]["claims"][0]["status"], "supported")

    def test_saved_replay_accepts_an_in_memory_injection(self):
        app = self.start_analysis()
        app.chat_input[0].set_value(QUESTION).run()
        self.assertFalse(app.exception)
        report_path, = (self.session_dir / "reports").glob("*assistant_report_request_1.json")
        report_before = report_path.read_bytes()
        manifest_before = (self.session_dir / "manifest.jsonl").read_bytes()
        replay_state = load_evidence_session(self.session_dir, 1)
        self.assertEqual(replay_state["final_report"][0]["content"], ORIGINAL_ANSWER)
        replay_state["final_report"][0]["content"] = EDITED_ANSWER

        self.calls.clear()
        self.answer_under_review = EDITED_ANSWER
        verification = VerifierAgent(self.credentials, self.verifier).execute(replay_state)
        result = EvidenceCheckerAgent(self.credentials, self.checker).execute(replay_state)

        self.assertEqual(self.calls, ["verifier", "evidence_checker"])
        self.assertTrue(verification.answers_question)
        self.assertIn(EDITED_ANSWER, self.evidence_plans[-1]["report"])
        self.assertEqual(result.claims[0]["status"], "contradicted")
        self.assertEqual(result.claims[0]["location"]["value"], "6173")
        self.assertEqual(report_path.read_bytes(), report_before)
        self.assertEqual((self.session_dir / "manifest.jsonl").read_bytes(), manifest_before)


if __name__ == "__main__":
    unittest.main()
