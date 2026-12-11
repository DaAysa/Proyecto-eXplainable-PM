from __future__ import annotations

import json
import re
from typing import Callable

from promoai.agents.contracts import (
    ProgressCallback,
    StructuredReport,
    VerificationResult,
)
from promoai.agents.state import ProcessState
from promoai.general_utils.llm_connection import LLMConnection, query_llm


_EMPTY_VALUES = {"", "nan", "none", "null", "inf", "-inf", "na", "n/a"}
# Requests or claims about the execution-dependency (causal) analysis.
DEPENDENCY_TERMS = re.compile(
    r"execution[- ]dependenc|upstream influence|dependency analysis|causal (?:dependenc|analysis|graph)",
    re.IGNORECASE,
)
# Text that openly says that analysis was not available.
UNAVAILABLE_TERMS = re.compile(
    r"(?:not|never) (?:been )?(?:available|enabled|run|performed|executed|computed)|"
    r"unavailable|disabled|could not be (?:run|performed|computed)",
    re.IGNORECASE,
)


def analysis_context(state) -> dict:
    """Read-only facts about the analysis that produced the report."""
    tables, broken = [], []
    for path, value in (state.get("saved_artifacts") or {}).items():
        description = value[0] if isinstance(value, (tuple, list)) and value else str(value)
        tables.append(str(description))
        if not str(path).lower().endswith(".csv"):
            continue
        try:
            import pandas as pd
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
        except Exception:
            continue
        if df.shape[0] == 0:
            broken.append({"description": str(description), "problem": "empty table (0 rows)"})
            continue
        values = df.iloc[:, 1:] if df.shape[1] > 1 else df
        cells = [str(v).strip().lower() for v in values.to_numpy().ravel()]
        if cells and all(c in _EMPTY_VALUES for c in cells):
            broken.append({"description": str(description), "problem": "all values are NaN or empty"})
    total_cases = None
    log = state.get("event_log")
    for col in ("case:concept:name", "case_id"):
        try:
            if log is not None and col in log.columns:
                total_cases = int(log[col].nunique())
                break
        except Exception:
            pass
    return {
        "causal_dependency_analysis_run": bool(state.get("causal_enabled", True)),
        "result_artifacts": tables,
        "broken_artifacts": broken,
        "total_cases_in_log": total_cases,
    }


class VerifierAgent:
    """Checks whether an Analyst report answers the latest user request.

    This agent assesses relevance and completeness only. It deliberately does
    not verify facts, metrics, provenance, writing style, or artifact content.
    """

    name = "Verifier"

    def __init__(
        self,
        credentials: LLMConnection,
        response_generator: Callable = query_llm,
    ):
        self._credentials = credentials
        self._response_generator = response_generator

    def execute(
        self,
        state: ProcessState,
        progress_callback: ProgressCallback | None = None,
    ) -> VerificationResult:
        messages = self._build_messages(
            state.latest_request
            if hasattr(state, "latest_request")
            else state["user_request"][-1],
            state["final_report"],
            analysis_context(state),
        )
        llm_args = dict(self._credentials.args or {})
        llm_args["artifact_session_dir"] = state["artifact_session_dir"]
        llm_args["agent_name"] = self.name
        llm_args["progress_callback"] = progress_callback

        self._notify(
            progress_callback,
            "request_started",
            attempt=1,
            total_attempts=1,
            provider=self._credentials.ai_provider,
            model=self._credentials.llm_name,
        )
        try:
            response = self._response_generator(
                messages,
                api_key=self._credentials.api_key,
                llm_name=self._credentials.llm_name,
                ai_provider=self._credentials.ai_provider,
                llm_args=llm_args,
            )
        except Exception as exc:
            self._notify(
                progress_callback,
                "request_failed",
                attempt=1,
                error=str(exc),
            )
            raise

        self._notify(progress_callback, "response_received", attempt=1)
        result = self._parse_response(response)
        result = self._dependency_rule(
            state.latest_request if hasattr(state, "latest_request") else state["user_request"][-1],
            self._report_as_text(state["final_report"]),
            analysis_context(state),
            result,
        )
        self._notify(progress_callback, "attempt_completed", attempt=1)
        return result

    @staticmethod
    def _dependency_rule(request, report_text, context, result):
        """Rule-based: a requested dependency analysis that was not run cannot be
        reported as if it had been run."""
        if (
            result.answers_question
            and not context.get("causal_dependency_analysis_run", True)
            and DEPENDENCY_TERMS.search(str(request))
            and DEPENDENCY_TERMS.search(report_text)
            and not UNAVAILABLE_TERMS.search(report_text)
        ):
            return VerificationResult(
                answers_question=False,
                explanation=(
                    "Automatic check: the request asks for the execution-dependency analysis, "
                    "which was not run, and the response presents results as if it had been. "
                    + result.explanation
                ),
                missing_aspects=result.missing_aspects + (
                    "Results of the execution-dependency analysis (it was not run)",
                ),
            )
        return result

    @staticmethod
    def _build_messages(
        user_request: str, report: StructuredReport | str, context: dict | None = None
    ) -> list[dict[str, str]]:
        report_text = VerifierAgent._report_as_text(report)
        context_text = (
            "\n\nANALYSIS CONTEXT (facts recorded by the system, not part of the response):\n"
            + json.dumps(context, ensure_ascii=False)
            if context else ""
        )
        return [
            {
                "role": "system",
                "content": (
                    "You are a response verifier. Determine only whether the "
                    "assistant response addresses the user's question or request. "
                    "Evaluate relevance and whether every explicit part of the request "
                    "is answered. Do not fact-check values, validate evidence or "
                    "provenance, critique writing style, or suggest a rewritten answer. "
                    "Return only valid JSON with this schema: "
                    '{"answers_question": true, "explanation": "brief reason", '
                    '"missing_aspects": ["unanswered part"]}. '
                    "Write explanation and missing_aspects in English, regardless of the "
                    "language of the request or evidence. If the request is fully answered, return an empty "
                    "missing_aspects list. If a requested result is reported as NaN, empty "
                    "or not computable, the question is not answered. "
                    "A response that says no result could be inferred, established or found "
                    "(e.g. 'no relationships could be inferred') does not answer the question, and "
                    "neither does one that relies on a result listed in broken_artifacts. "
                    "When the request asks which items (activities, attributes, issues, variants), "
                    "the response must name each item explicitly; generic wording such as "
                    "'pathways', 'other attributes' or 'several activities' leaves that part unanswered. "
                    "Grouping items that share the same value is acceptable when every item is named "
                    "with its value. "
                    "If the request asks for a specific analysis or method (for example the "
                    "execution-dependency analysis) and the analysis context says it was not run, "
                    "or the response presents a different method's result (such as directly "
                    "preceding activities) as that analysis, that part is not answered."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"USER REQUEST:\n{user_request}\n\n"
                    f"ASSISTANT RESPONSE:\n{report_text}"
                    f"{context_text}"
                ),
            },
        ]

    @staticmethod
    def _report_as_text(report: StructuredReport | str) -> str:
        if isinstance(report, str):
            return report

        parts: list[str] = []
        for block in report:
            block_type = block.get("type")
            if block_type == "text":
                parts.append(str(block.get("content", "")))
            elif block_type == "artifact":
                parts.append("[The response includes a supporting artifact here.] ")
        return "\n\n".join(parts).strip()

    @staticmethod
    def _parse_response(response: str) -> VerificationResult:
        candidate = response.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
        if fenced:
            candidate = fenced.group(1)
        else:
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start >= 0 and end > start:
                candidate = candidate[start : end + 1]

        try:
            payload = json.loads(candidate)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("Verifier returned an invalid JSON response.") from exc

        answers_question = payload.get("answers_question")
        explanation = payload.get("explanation")
        missing_aspects = payload.get("missing_aspects", [])
        if not isinstance(answers_question, bool):
            raise ValueError("Verifier field 'answers_question' must be boolean.")
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("Verifier field 'explanation' must be a non-empty string.")
        if not isinstance(missing_aspects, list) or not all(
            isinstance(item, str) and item.strip() for item in missing_aspects
        ):
            raise ValueError("Verifier field 'missing_aspects' must be a list of strings.")

        return VerificationResult(
            answers_question=answers_question,
            explanation=explanation.strip(),
            missing_aspects=tuple(item.strip() for item in missing_aspects),
        )

    def _notify(
        self,
        callback: ProgressCallback | None,
        event: str,
        **details,
    ) -> None:
        if callback is not None:
            callback({"event": event, "agent": self.name, **details})
