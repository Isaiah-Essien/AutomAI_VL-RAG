"""
Resolve the long-term summary user message: Langfuse first when configured, else in-repo v1.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional

from fastapi import HTTPException, status

from app.core.models import PatientEvidence
from app.core.summary_data_profile import SummaryDataProfile
from app.core.summary_user_prompt_resolution import ResolvedSummaryUserPrompt
from app.integrations.langfuse_integration import parse_langfuse_prompt_identifier
from app.prompts.redcar_prompt_v1 import RedcarPromptV1
from app.utils.config import Settings

if TYPE_CHECKING:
    from app.integrations.langfuse_integration import LangfusePromptClient

logger = logging.getLogger(__name__)


class SummaryUserPromptResolver:
    """
    Chooses the summary user prompt: remote Langfuse text prompt is the default whenever
    credentials and client are available; otherwise ``RedcarPromptV1`` from the codebase.
    """

    def __init__(
        self,
        settings: Settings,
        langfuse_prompt_client: Optional["LangfusePromptClient"],
    ) -> None:
        self._settings = settings
        self._langfuse_prompt = langfuse_prompt_client

    def resolve(
        self,
        *,
        patient_evidence: PatientEvidence,
        chunk_texts: Optional[List[str]],
        raw_case_note_chunk_texts: Optional[List[str]],
        data_profile: Optional[SummaryDataProfile],
    ) -> ResolvedSummaryUserPrompt:
        """Build variables, prefer Langfuse compile, log origin and identifiers."""
        variables = RedcarPromptV1.build_variable_map(
            patient_evidence,
            chunk_texts=chunk_texts,
            raw_case_note_chunk_texts=raw_case_note_chunk_texts,
            data_profile=data_profile,
        )
        lf = self._settings.langfuse
        identifier = lf.summary_prompt_name if lf else ""
        label = lf.summary_prompt_label if lf else ""
        folder, title = parse_langfuse_prompt_identifier(identifier)

        required = self._settings.langfuse_summary_prompt_required

        if self._langfuse_prompt is not None:
            remote, managed_prompt = self._langfuse_prompt.compile_summary_user_prompt(variables)
            if remote:
                logger.info(
                    "Summary user prompt: origin=langfuse (default) folder=%s prompt_title=%s "
                    "label=%s full_identifier=%s",
                    folder or "(none)",
                    title or identifier,
                    label,
                    identifier,
                )
                return ResolvedSummaryUserPrompt(
                    text=remote,
                    prompt_source="langfuse_text_prompt",
                    origin="langfuse",
                    langfuse_full_identifier=identifier,
                    langfuse_prompt_folder=folder,
                    langfuse_prompt_title=title or identifier,
                    langfuse_prompt_label=label,
                    langfuse_managed_prompt=managed_prompt,
                )
            if required:
                logger.error(
                    "Langfuse summary prompt required but compile failed (folder=%s title=%s).",
                    folder or "(none)",
                    title or identifier,
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        "Summary prompt could not be loaded from Langfuse. "
                        "Check LANGFUSE_SUMMARY_PROMPT_NAME, LANGFUSE_PROMPT_LABEL, and the prompt body in Langfuse."
                    ),
                )
            logger.warning(
                "Summary user prompt: falling back to in-repo RedcarPromptV1 because Langfuse "
                "compile failed or returned a non-text prompt. Expected remote: folder=%s "
                "prompt_title=%s label=%s full_identifier=%s",
                folder or "(none)",
                title or identifier,
                label,
                identifier,
            )
            return ResolvedSummaryUserPrompt(
                text=RedcarPromptV1.render_user_message(variables),
                prompt_source="redcar_prompt_v1_local_fallback",
                origin="codebase",
                langfuse_full_identifier=identifier,
                langfuse_prompt_folder=folder,
                langfuse_prompt_title=title or identifier,
                langfuse_prompt_label=label,
            )

        if required:
            logger.error(
                "LANGFUSE_SUMMARY_PROMPT_REQUIRED is true but Langfuse prompt client is unavailable.",
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Summary prompt must be served from Langfuse (LANGFUSE_SUMMARY_PROMPT_REQUIRED). "
                    "Set LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_BASE_URL, install langfuse, "
                    "or set LANGFUSE_SUMMARY_PROMPT_REQUIRED=false for local in-repo prompts."
                ),
            )

        logger.info(
            "Summary user prompt: origin=codebase (Langfuse not configured; set LANGFUSE_SECRET_KEY, "
            "LANGFUSE_PUBLIC_KEY, LANGFUSE_BASE_URL for remote prompts). prompt_version=%s",
            RedcarPromptV1.VERSION,
        )
        return ResolvedSummaryUserPrompt(
            text=RedcarPromptV1.render_user_message(variables),
            prompt_source="redcar_prompt_v1_local",
            origin="codebase",
            langfuse_full_identifier="",
            langfuse_prompt_folder="",
            langfuse_prompt_title="",
            langfuse_prompt_label="",
        )
