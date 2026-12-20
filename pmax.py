import html
import os
from contextlib import ExitStack
from io import BytesIO
from threading import Event
from typing import Dict, List, Union

import markdown
import pandas as pd
import pm4py
import streamlit as st
from constants import MAX_FILE_SIZE
from powl import import_event_log

# Dev only: touching .pmax_dev_reload makes the next run re-import promoai.agents
# (picks up code changes without restarting Streamlit). No effect if the file does not exist.
import sys as _sys
_reload_flag = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pmax_dev_reload")
if os.path.exists(_reload_flag):
    _stamp = os.path.getmtime(_reload_flag)
    if getattr(_sys, "_pmax_reload_stamp", None) != _stamp:
        for _name in [m for m in list(_sys.modules) if m.startswith("promoai.agents")]:
            del _sys.modules[_name]
        _sys._pmax_reload_stamp = _stamp

from promoai.agents.agents import init_state
from promoai.agents.contracts import StructuredReport
from promoai.agents.workflow import PMaxWorkflow
from promoai.general_utils.artifact_store import (
    append_manifest_entry,
    ARTIFACTS_ROOT,
    create_analysis_session,
    create_managed_path,
    disk_cleanup,
    write_bytes_artifact,
    write_text_artifact,
)
from promoai.general_utils.constants import ENABLE_PATH_EXPOSURE
from promoai.general_utils.llm_connection import LLMConnection
from xhtml2pdf import pisa


def get_active_artifact_session_dir() -> str | None:
    agent_state = st.session_state.get("agent_state")
    if agent_state and agent_state.get("artifact_session_dir"):
        return agent_state["artifact_session_dir"]
    return st.session_state.get("artifact_session_dir")


def _dev_mode_enabled() -> bool:
    """True when the local-path test mode is on (env var or .pmax_dev_log_path.txt)."""
    if os.environ.get("PMAX_DEV_LOG_PATH", "").strip():
        return True
    return os.path.isfile(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pmax_dev_log_path.txt")
    )


class LocalEventLogFile:
    """Dev/test helper: mimics Streamlit's UploadedFile for a log read from disk.

    Only used when the PMAX_DEV_LOG_PATH environment variable is set.
    """

    def __init__(self, path: str):
        self.path = path
        self.name = os.path.basename(path)
        with open(path, "rb") as f:
            self._bytes = f.read()
        self.size = len(self._bytes)

    def read(self) -> bytes:
        return self._bytes


def _selected_option(name: str, widget_key: str, default: bool = True) -> bool:
    """Value chosen in the setup form (kept after the form disappears)."""
    selected = st.session_state.get("pmax_selected_options") or {}
    if name in selected:
        return bool(selected[name])
    return bool(st.session_state.get(widget_key, default))


def persist_uploaded_event_log(uploaded_file) -> tuple[str, str, pd.DataFrame]:
    artifact_session_dir = create_analysis_session("pmax")
    file_bytes = uploaded_file.read()
    raw_log_path = write_bytes_artifact(
        artifact_session_dir,
        "inputs",
        uploaded_file.name,
        file_bytes,
        description=f"uploaded_{uploaded_file.name}",
        prefix="event_log_raw",
    )
    append_manifest_entry(
        artifact_session_dir,
        category="inputs",
        file_path=raw_log_path,
        description="Uploaded event log file.",
        artifact_type="uploaded_event_log",
        extra={"original_name": uploaded_file.name, "size_bytes": len(file_bytes)},
    )

    log = import_event_log(raw_log_path)
    normalized_log = (
        log if isinstance(log, pd.DataFrame) else pm4py.convert_to_dataframe(log)
    )
    normalized_log_path = create_managed_path(
        artifact_session_dir,
        "event_logs",
        "uploaded_event_log_normalized",
        ".csv",
        prefix="event_log",
    )
    normalized_log.to_csv(normalized_log_path, index=False)
    append_manifest_entry(
        artifact_session_dir,
        category="event_logs",
        file_path=normalized_log_path,
        description="Normalized event log snapshot right after import.",
        artifact_type="event_log_snapshot",
        extra={"rows": len(normalized_log), "columns": list(normalized_log.columns)},
    )
    return artifact_session_dir, raw_log_path, normalized_log


def persist_pdf_report(pdf_bytes: bytes) -> str | None:
    artifact_session_dir = get_active_artifact_session_dir()
    if not artifact_session_dir:
        return None

    pdf_path = write_bytes_artifact(
        artifact_session_dir,
        "reports",
        "pmax_analysis_report.pdf",
        pdf_bytes,
        description="pmax_analysis_report",
        prefix="pdf_report",
    )
    append_manifest_entry(
        artifact_session_dir,
        category="reports",
        file_path=pdf_path,
        description="PDF export of the PMAx chat report.",
        artifact_type="pdf_report",
        extra={"size_bytes": len(pdf_bytes)},
    )
    return pdf_path


def export_messages_to_pdf(messages) -> bytes:
    html_content = f"""
    <html>
    <head>
        <style>
            @page {{ size: a4; margin: 1cm; }}
            body {{ font-family: Helvetica, Arial, sans-serif; font-size: 10pt; line-height: 1.5; }}
            .user {{ color: #2e77d0; font-weight: bold; margin-top: 15px; border-bottom: 1px solid #2e77d0; }}
            .assistant {{ color: #e63946; font-weight: bold; margin-top: 15px; border-bottom: 1px solid #e63946; }}
            .text {{ margin-bottom: 10px; }}
            table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
            th, td {{ border: 1px solid #ccc; padding: 4px; text-align: left; font-size: 8pt; }}
            th {{ background-color: #f2f2f2; }}
            img {{ max-width: 100%; height: auto; display: block; margin: 10px auto; }}
        </style>
    </head>
    <body>
        <h1 style="text-align: center;">PMAx Analysis Report</h1>
    """

    for msg in messages:
        role_label = "User" if msg["role"] == "user" else "PMAx"
        html_content += f"<div class='{msg['role']}'>{role_label}</div>"

        blocks = msg["content"]
        if not isinstance(blocks, list):
            blocks = [{"type": "text", "content": blocks}]

        for block in blocks:
            b_type = block.get("type")
            b_val = block.get("content")

            if b_type == "text":
                # Use markdown library for cleaner HTML (faster for the PDF engine)
                clean_text = markdown.markdown(b_val)
                html_content += f"<div class='text'>{clean_text}</div>"

            elif b_type == "artifact":
                if os.path.exists(b_val):
                    if b_val.lower().endswith((".png", ".jpg", ".jpeg")):
                        # INSTEAD OF BASE64: Use absolute file path
                        abs_path = os.path.abspath(b_val)
                        html_content += (
                            f"<div class='text'><img src='{abs_path}'></div>"
                        )

                    elif b_val.lower().endswith(".csv"):
                        df = pd.read_csv(b_val)
                        # LIMIT ROWS: PDF tables shouldn't be 1000 rows long
                        if len(df) > 30:
                            html_content += (
                                "<p><i>(Showing first 30 rows of data)</i></p>"
                            )
                            df = df.head(30)
                        html_content += df.to_html(index=False)

            elif b_type == "code":
                # Same label and content as the "Generated code" expander.
                label = block.get("label", "Generated code")
                html_content += f"<div class='text'><b>{html.escape(str(label))}</b></div>"
                html_content += (
                    "<pre style='font-size: 7pt; background-color: #f6f6f6; "
                    "padding: 4px;'>" + html.escape(str(b_val)) + "</pre>"
                )

            elif b_type == "verification":
                # Same heading and content as the verification expander.
                verification = b_val or {}
                answers_question = verification.get("answers_question", False)
                status = (
                    "Answers the question"
                    if answers_question
                    else "Does not fully answer the question"
                )
                icon = "✅" if answers_question else "⚠️"
                html_content += f"<div class='text'><b>{icon} Response verification: {status}</b></div>"
                html_content += (
                    "<div class='text'>"
                    + markdown.markdown(verification.get("explanation", ""))
                    + "</div>"
                )
                missing_aspects = verification.get("missing_aspects", [])
                if missing_aspects:
                    html_content += "<div class='text'><b>Missing aspects:</b><ul>"
                    for aspect in missing_aspects:
                        html_content += f"<li>{html.escape(str(aspect))}</li>"
                    html_content += "</ul></div>"

            elif b_type == "evidence_check":
                # Same heading and content as the evidence-check expander.
                check = b_val or {}
                html_content += (
                    f"<div class='text'><b>{html.escape(_evidence_check_heading(check))}</b></div>"
                )
                if check.get("unavailable"):
                    html_content += (
                        "<div class='text'>"
                        + markdown.markdown(check.get("explanation", ""))
                        + "</div>"
                    )
                else:
                    html_content += (
                        "<div class='text'>"
                        + markdown.markdown(_evidence_check_summary(check))
                        + "</div>"
                    )
                    html_content += "<h4>Question coverage</h4><ul>"
                    for part in check.get("question_parts", []):
                        html_content += (
                            f"<li><b>{html.escape(str(part.get('status')))}</b> — "
                            f"{html.escape(str(part.get('question')))}"
                        )
                        if part.get("explanation"):
                            html_content += f"<br/><i>{html.escape(str(part['explanation']))}</i>"
                        if part.get("probable_cause"):
                            html_content += (
                                f"<br/><i>Probable cause: {html.escape(str(part['probable_cause']))}</i>"
                            )
                        html_content += "</li>"
                    html_content += "</ul><h4>Claims</h4><ul>"
                    for claim in check.get("claims", []):
                        html_content += (
                            f"<li><b>{html.escape(str(claim.get('status')))}</b> — "
                            f"{html.escape(str(claim.get('text')))}"
                        )
                        if claim.get("explanation"):
                            html_content += f"<br/><i>{html.escape(str(claim['explanation']))}</i>"
                        if claim.get("location"):
                            html_content += (
                                "<br/><i>"
                                + html.escape(_format_evidence_location(claim["location"]))
                                + "</i>"
                            )
                        html_content += "</li>"
                    html_content += "</ul>"
                    if check.get("confidence_rule"):
                        html_content += (
                            f"<div class='text'><i>Confidence rule: {html.escape(str(check['confidence_rule']))}</i></div>"
                        )
                    if check.get("provenance") == "inferred_order_no_context":
                        html_content += (
                            "<div class='text'><i>Association inferred from save order. "
                            "Historical context is not available.</i></div>"
                        )

    html_content += "</body></html>"

    pdf_buffer = BytesIO()
    # xhtml2pdf works better with file paths if we provide a path helper
    pisa_status = pisa.CreatePDF(html_content, dest=pdf_buffer)

    return None if pisa_status.err else pdf_buffer.getvalue()


def _evidence_check_heading(check: dict) -> str:
    """Build the compact, confidence-led heading used by evidence checks."""
    confidence = str(check.get("confidence") or "not available").strip().lower()
    presentations = {
        "high": ("🟢", "High confidence"),
        "medium": ("🟡", "Medium confidence"),
        "low": ("🔴", "Low confidence"),
        "not available": ("⚪", "Confidence not available"),
    }
    icon, label = presentations.get(
        confidence, ("⚪", f"{confidence.capitalize()} confidence")
    )
    return f"{icon} Evidence check: {label}"


def _evidence_check_summary(check: dict) -> str:
    """Summarize existing checker results without reassessing their statuses."""
    parts = check.get("question_parts", [])
    factual_claims = [
        claim for claim in check.get("claims", []) if claim.get("kind") == "fact"
    ]
    if not parts and not factual_claims:
        return "The response was checked against the available evidence."

    fragments = []
    if factual_claims:
        supported = sum(
            claim.get("status") == "supported" for claim in factual_claims
        )
        fragments.append(
            f"{supported} of {len(factual_claims)} factual claims are supported"
        )
    if parts:
        answered = sum(part.get("status") == "answered" for part in parts)
        fragments.append(f"{answered} of {len(parts)} question parts are answered")
    return "Evidence summary: " + ", and ".join(fragments) + "."


def _format_evidence_location(location: dict) -> str:
    """Render a validated evidence reference as a readable inline citation."""
    source = location.get("artifact_id") or location.get("source_id")
    if isinstance(source, str):
        source = source.rsplit("/", 1)[-1]

    details = [str(source)] if source else []
    for key in ("row", "column", "value"):
        value = location.get(key)
        if value is not None:
            details.append(f"{key} {value}")
    return "Evidence: " + ", ".join(details)


def _display_artifact(path: str) -> None:
    if not os.path.exists(path):
        st.error(f"File missing: {path}")
        return

    if path.lower().endswith((".png", ".jpg", ".jpeg", ".svg")):
        st.image(path, width="stretch")
    elif path.lower().endswith((".csv", ".parquet")):
        df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_parquet(path)
        if len(df) > 30:
            st.markdown(
                "<p><i>(Showing first 30 rows of data)</i></p>",
                unsafe_allow_html=True,
            )
            df = df.head(30)
        st.dataframe(df, width="stretch")


def display_chat_message(role: str, content: Union[str, List[Dict[str, str]]]):
    """Renders either a simple string or structured chat blocks."""
    with st.chat_message(role):
        if isinstance(content, list):
            for block in content:
                b_type = block.get("type")
                b_val = block.get("content")

                if b_type == "text":
                    st.markdown(b_val)

                elif b_type == "code":
                    label = block.get("label", "Generated code")
                    language = block.get("language", "python")
                    expanded = block.get("expanded", False)
                    with st.expander(label, expanded=expanded):
                        st.code(b_val, language=language)

                elif b_type == "artifact":
                    st.markdown("**Artifact:**")
                    _display_artifact(b_val)

                elif b_type == "verification":
                    verification = b_val or {}
                    answers_question = verification.get("answers_question", False)
                    status = (
                        "Answers the question"
                        if answers_question
                        else "Does not fully answer the question"
                    )
                    icon = "✅" if answers_question else "⚠️"
                    with st.expander(
                        f"{icon} Response verification: {status}", expanded=False
                    ):
                        st.markdown(verification.get("explanation", ""))
                        missing_aspects = verification.get("missing_aspects", [])
                        if missing_aspects:
                            st.markdown("**Missing aspects:**")
                            for aspect in missing_aspects:
                                st.markdown(f"- {aspect}")
                elif b_type == "evidence_check":
                    check = b_val or {}
                    with st.expander(
                        _evidence_check_heading(check),
                        expanded=False,
                    ):
                        if check.get("unavailable"):
                            st.markdown(check.get("explanation", ""))
                        else:
                            st.markdown(_evidence_check_summary(check))

                            st.markdown("#### Question coverage")
                            for part in check.get("question_parts", []):
                                st.markdown(
                                    f"- **{part['status']}** — {part['question']}"
                                )
                                if part.get("explanation"):
                                    st.caption(part["explanation"])
                                if part.get("probable_cause"):
                                    st.caption(
                                        f"Probable cause: {part['probable_cause']}"
                                    )

                            st.markdown("#### Claims")
                            for claim in check.get("claims", []):
                                st.markdown(f"- **{claim['status']}** — {claim['text']}")
                                if claim.get("explanation"):
                                    st.caption(claim["explanation"])
                                if claim.get("location"):
                                    st.caption(
                                        _format_evidence_location(claim["location"])
                                    )

                            if check.get("confidence_rule"):
                                st.caption(
                                    f"Confidence rule: {check['confidence_rule']}"
                                )
                            if check.get("provenance") == "inferred_order_no_context":
                                st.caption(
                                    "Association inferred from save order. Historical context "
                                    "is not available."
                                )
        else:
            st.markdown(content)


def _edit_analyst_report(
    report: StructuredReport | str, request_index: int
) -> StructuredReport | str | None:
    """Collect text edits while retaining the shape of the in-memory report."""
    blocks = (
        report if isinstance(report, list) else [{"type": "text", "content": report}]
    )
    edits = {}
    with st.form("pmax_analyst_checkpoint_form", enter_to_submit=False):
        st.markdown("#### Analyst response")
        for index, block in enumerate(blocks):
            if block.get("type") == "text":
                edits[index] = st.text_area(
                    f"Text block {index + 1}",
                    value=block["content"],
                    key=f"pmax_analyst_text_{request_index}_{index}",
                )
            elif block.get("type") == "artifact":
                st.markdown("**Artifact (read-only)**")
                _display_artifact(block["content"])
        submitted = st.form_submit_button("Continuar con las verificaciones")

    if not submitted:
        return None
    for index, text in edits.items():
        if not isinstance(text, str) or (
            not text.strip() and text != blocks[index]["content"]
        ):
            st.error(f"Text block {index + 1} cannot be blank.")
            return None
    if isinstance(report, str):
        return edits[0]
    return [
        {**block, "content": edits[index]} if index in edits else block
        for index, block in enumerate(blocks)
    ]


def chat(llm_credentials: LLMConnection):
    # Dev/test only: a reset that is available even after an interrupted or
    # failed request (the regular Reset only appears after a completed one).
    if _dev_mode_enabled() and st.sidebar.button(
        "Reset tras error (dev)", key="pmax_dev_reset", use_container_width=True
    ):
        st.session_state["setup_complete"] = False
        for key in (
            "uploaded_log", "uploaded_log_path", "agent_state", "artifact_session_dir",
            "messages", "pdf_bytes", "pdf_signature", "pmax_causal_enabled",
            "pmax_response_validation_enabled", "pmax_evidence_check_enabled",
            "pmax_selected_options", "pmax_manual_analyst_checkpoint_enabled",
            "pmax_pending_analyst_checkpoint",
        ):
            if key in st.session_state:
                del st.session_state[key]
        st.session_state["resettable"] = False
        st.rerun()
    # delete old artifacts from previous sessions to save disk space
    disk_cleanup(ARTIFACTS_ROOT, ttl=3)
    if "pdf_bytes" not in st.session_state:
        st.session_state["pdf_bytes"] = None
    if "pdf_signature" not in st.session_state:
        st.session_state["pdf_signature"] = 0

    checkpoint = st.session_state.get("pmax_pending_analyst_checkpoint")
    if checkpoint is not None and (finished := checkpoint.get("finished")) is not None:
        if not finished.is_set():
            with st.spinner("Checking the response..."):
                finished.wait()
        if checkpoint.get("completed"):
            st.session_state.pop("pmax_pending_analyst_checkpoint", None)
            st.session_state["resettable"] = len(st.session_state.messages)
            checkpoint = None
        else:
            checkpoint.pop("finished", None)

    messages = st.session_state.messages
    for message in messages:
        display_chat_message(message["role"], message["content"])

    if checkpoint is not None:
        agent_state = st.session_state.agent_state
        edited_report = _edit_analyst_report(
            agent_state["final_report"], len(agent_state["user_request"])
        )
        if edited_report is None:
            return
        code_block = checkpoint["code_block"]
    elif prompt := st.chat_input("Enter your message here..."):
        artifact_session_dir = get_active_artifact_session_dir()
        if artifact_session_dir:
            prompt_path = write_text_artifact(
                artifact_session_dir,
                "requests",
                f"user_request_{len(messages)}",
                prompt,
                suffix=".md",
                prefix="request",
            )
            append_manifest_entry(
                artifact_session_dir,
                category="requests",
                file_path=prompt_path,
                description="User request submitted to PMAx.",
                artifact_type="user_request",
            )
        display_chat_message("user", prompt)
        messages.append({"role": "user", "content": prompt})

        # Add user message to chat history
        if "agent_state" not in st.session_state:
            st.session_state.agent_state = init_state(
                user_request=prompt,
                event_log=st.session_state["uploaded_log"],
                artifact_session_dir=artifact_session_dir,
                source_log_path=st.session_state.get("uploaded_log_path"),
                causal_enabled=_selected_option(
                    "causal", "pmax_causal_enabled"
                ),
                response_validation_enabled=_selected_option(
                    "response_validation", "pmax_response_validation_enabled"
                ),
                evidence_check_enabled=_selected_option(
                    "evidence_check", "pmax_evidence_check_enabled"
                ),
            )
        elif hasattr(st.session_state.agent_state, "add_request"):
            st.session_state.agent_state.add_request(prompt)
        else:
            st.session_state.agent_state["user_request"].append(prompt)
        agent_state = st.session_state.agent_state
        agent_state["response_verification"] = None
        agent_state["evidence_check"] = None
    else:
        return

    if checkpoint is None:
        assistant_placeholder = st.empty()
    workflow = PMaxWorkflow(llm_credentials)
    status_label = (
        "Checking the response..." if checkpoint is not None else "Processing your request..."
    )
    with st.status(status_label, expanded=True) as progress, ExitStack() as on_exit:
        # On resume, publish the final message before the next Streamlit render
        # can interrupt execution for a rerun.
        verification_progress = []
        write_progress = (
            verification_progress.append if checkpoint is not None else progress.write
        )

        def show_llm_progress(event: dict) -> None:
            agent = event.get("agent", "Agent")
            attempt = event.get("attempt")
            if event["event"] == "request_started":
                write_progress(
                    f"📡 **{agent} → LLM:** request {attempt}/{event['total_attempts']} "
                    f"to `{event['provider']}` / `{event['model']}`."
                )
            elif event["event"] == "response_received":
                write_progress(f"📥 **LLM → {agent}:** response received for request {attempt}.")
            elif event["event"] == "attempt_retry":
                write_progress(
                    f"🔁 **{agent}:** request {attempt} could not be used; asking the LLM to correct it."
                )
            elif event["event"] == "request_retry":
                write_progress(
                    f"⏳ **{agent} → LLM:** temporary service error; retrying the same "
                    f"request in {event['wait_seconds']:.1f}s "
                    f"(service attempt {attempt}/{event['total_attempts']})."
                )
            elif event["event"] == "attempt_completed":
                write_progress(f"✅ **{agent}:** request {attempt} completed successfully.")
            elif event["event"] == "request_failed":
                write_progress(f"❌ **{agent} → LLM:** request {attempt} failed before a response was received.")

        if checkpoint is None:
            progress.write("⏳ **Engineer:** preparing the event log and your request.")
            progress.write("🤖 **Engineer:** asking the model to generate preprocessing code.")
            try:
                engineer_result = workflow.run_engineer(
                    agent_state,
                    progress_callback=show_llm_progress,
                )
            except Exception as e:
                progress.update(label="Engineer could not complete the request", state="error")
                st.error(f"Error during calling the Engineer: {e}")
                return

            progress.write("✅ **Engineer:** generated and executed the preprocessing code.")

            code_block = {
                "type": "code",
                "content": engineer_result.generated_code,
                "language": "python",
                "label": "Generated code",
                "expanded": False,
            }
            with assistant_placeholder.container():
                display_chat_message(
                    "assistant",
                    [code_block, {"type": "text", "content": "_Generating report..._"}],
                )

            progress.write("📊 **Analyst:** reviewing the processed event log and preparing the report.")
            progress.write("🤖 **Analyst:** asking the model to generate the analysis.")
            try:
                workflow.run_analyst(
                    agent_state,
                    progress_callback=show_llm_progress,
                )
            except Exception as e:
                progress.update(label="Analyst could not complete the report", state="error")
                st.error(f"Error during calling the Analyst: {e}")
                return

            progress.write("✅ **Analyst:** report generated.")
            if _selected_option(
                "manual_analyst_checkpoint",
                "pmax_manual_analyst_checkpoint_enabled",
                default=False,
            ):
                st.session_state["pmax_pending_analyst_checkpoint"] = {
                    "code_block": code_block
                }
                st.rerun()
        else:
            # Concurrent reruns may see the same submit event. Only its owner
            # runs the checks, and a subsequent run can wait for the final message.
            finished = Event()
            if checkpoint.setdefault("finished", finished) is not finished:
                st.rerun()
            on_exit.callback(finished.set)
            agent_state["final_report"] = edited_report

        if agent_state.get("response_validation_enabled", False):
            write_progress(
                "🔎 **Verifier:** checking whether the report answers your request."
            )
            try:
                workflow.run_verifier(agent_state, progress_callback=show_llm_progress)
                write_progress("✅ **Verifier:** response verification completed.")
            except Exception as e:
                agent_state["response_verification"] = {
                    "unavailable": True,
                    "explanation": str(e),
                }
                write_progress(
                    "⚠️ **Verifier:** verification was unavailable; the analyst report was preserved."
                )
        if agent_state.get("evidence_check_enabled", False):
            write_progress("**EvidenceChecker** checking the evidence supporting the response.")
            try:
                workflow.run_evidence_checker(agent_state, progress_callback=show_llm_progress)
                write_progress("**EvidenceChecker** review completed.")
            except Exception as e:
                write_progress(f"**EvidenceChecker** unavailable. {e}")

        if checkpoint is None:
            progress.update(label="Request completed", state="complete", expanded=True)

        report = agent_state["final_report"]
        report_blocks = (
            report if isinstance(report, list) else [{"type": "text", "content": report}]
        )
        assistant_content = [code_block, *report_blocks]

        verification = agent_state.get("response_verification")
        if verification and not verification.get("unavailable", False):
            assistant_content.append(
                {
                    "type": "verification",
                    "content": verification,
                }
            )

        evidence_check = agent_state.get("evidence_check")
        if evidence_check:
            assistant_content.append({"type": "evidence_check", "content": evidence_check})

        if checkpoint is None:
            with assistant_placeholder.container():
                display_chat_message("assistant", assistant_content)

        messages.append({"role": "assistant", "content": assistant_content})
        if checkpoint is not None:
            checkpoint["completed"] = True
            for message in verification_progress:
                progress.write(message)
            progress.update(label="Request completed", state="complete", expanded=True)

    # Dev/test only: save PMAx's own PDF export of the chat into the session.
    if _dev_mode_enabled():
        try:
            pdf_bytes = export_messages_to_pdf(messages)
            if pdf_bytes:
                persist_pdf_report(pdf_bytes)
        except Exception as e:
            print(f"[pmax dev] PDF export failed: {e}")
    resettable = len(messages)
    if checkpoint is not None:
        st.session_state.pop("pmax_pending_analyst_checkpoint", None)
    if checkpoint is not None or st.session_state["resettable"] != resettable:
        st.session_state["resettable"] = resettable
        st.rerun()


def run_page():
    st.title("🤖 PMAx")

    st.subheader("Your Process Mining Expert Agent")

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": "Hey! I am PMAx. How can I help you today?",
            }
        ]

    if "setup_complete" not in st.session_state:
        st.session_state["setup_complete"] = False
    if "pmax_causal_enabled" not in st.session_state:
        st.session_state["pmax_causal_enabled"] = True
    if "pmax_response_validation_enabled" not in st.session_state:
        st.session_state["pmax_response_validation_enabled"] = True
    if "pmax_evidence_check_enabled" not in st.session_state:
        st.session_state["pmax_evidence_check_enabled"] = True

    artifact_session_dir = get_active_artifact_session_dir()
    if artifact_session_dir and ENABLE_PATH_EXPOSURE:
        st.sidebar.caption("Artifact folder")
        st.sidebar.code(artifact_session_dir, language=None)
        st.sidebar.caption(
            "The manifest is stored as `manifest.jsonl` inside this folder."
        )

    if not st.session_state["setup_complete"]:

        with st.form(key="model_gen_form"):
            st.markdown("### 🛠️ Agents Setup")
            uploaded_log = st.file_uploader(
                "For **using an agent**, upload an event log:",
                type=["xes", "gz", "csv"],
                max_upload_size=MAX_FILE_SIZE,
            )
            dev_log_default = os.environ.get("PMAX_DEV_LOG_PATH", "").strip()
            dev_log_file = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), ".pmax_dev_log_path.txt"
            )
            if not dev_log_default and os.path.isfile(dev_log_file):
                with open(dev_log_file, encoding="utf-8-sig") as f:
                    dev_log_default = f.read().strip()
            dev_log_path = ""
            if dev_log_default:
                dev_log_path = st.text_input(
                    "Dev: load event log from local path (used when no file is uploaded)",
                    value=dev_log_default,
                    key="pmax_dev_log_path",
                )
            st.toggle(
                "Enable causal analysis",
                key="pmax_causal_enabled",
                help=(
                    "Allow the agents to use SAX4BPM causal execution-dependency "
                    "analysis when a request calls for it."
                ),
            )
            st.toggle(
                "Enable response verification",
                key="pmax_response_validation_enabled",
                help=(
                    "Use a separate verifier agent to check whether the analyst's "
                    "report answers the question. This does not fact-check the report."
                ),
            )
            st.toggle(
                "Enable evidence checking",
                key="pmax_evidence_check_enabled",
                help="Check the Analyst response against its artifacts and context using EvidenceChecker.",
            )
            st.toggle(
                "Enable manual Analyst response checkpoint",
                value=False,
                key="pmax_manual_analyst_checkpoint_enabled",
                help=(
                    "Pause after the Analyst on every request so you can edit "
                    "the response before verification."
                ),
            )
            submission_button = st.form_submit_button(label="Start Analysis")
            if submission_button:
                # Keep the selected values after Streamlit removes the setup widgets.
                st.session_state["pmax_selected_options"] = {
                    "causal": st.session_state.get("pmax_causal_enabled", True),
                    "response_validation": st.session_state.get(
                        "pmax_response_validation_enabled", True
                    ),
                    "evidence_check": st.session_state.get(
                        "pmax_evidence_check_enabled", True
                    ),
                    "manual_analyst_checkpoint": st.session_state.get(
                        "pmax_manual_analyst_checkpoint_enabled", False
                    ),
                }
                if "llm_credentials" not in st.session_state:
                    st.error(
                        body="Please complete the setup on the main page!", icon="⚠️"
                    )
                    return
                if uploaded_log is None and dev_log_path.strip():
                    try:
                        uploaded_log = LocalEventLogFile(dev_log_path.strip())
                    except Exception as e:
                        st.error(body=f"Could not read local event log: {e}", icon="⚠️")
                        return
                if uploaded_log is None:
                    st.error(body="No file is selected!", icon="⚠️")
                    return
                try:
                    with st.spinner("Uploading and processing the event log..."):
                        (
                            artifact_session_dir,
                            raw_log_path,
                            log,
                        ) = persist_uploaded_event_log(uploaded_log)
                        if "uploaded_log" not in st.session_state:
                            st.session_state["uploaded_log"] = log
                            st.session_state["uploaded_log_path"] = raw_log_path
                            st.session_state[
                                "artifact_session_dir"
                            ] = artifact_session_dir
                            st.session_state["setup_complete"] = True
                            st.rerun()
                except Exception as e:
                    st.error(body=f"Error : {e}", icon="⚠️")
                    return

    else:
        if "llm_credentials" not in st.session_state:
            st.error(
                body="LLM credentials are missing! Please go back to the settings and enter your credentials.",
                icon="⚠️",
            )
            return
        chat(st.session_state["llm_credentials"])


if __name__ in {"__main__", "__page__"}:
    os.environ["MPLBACKEND"] = "Agg"
    run_page()
