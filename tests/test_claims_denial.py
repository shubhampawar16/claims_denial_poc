"""
Offline tests for the main app (claims_denial_groq_llama.py).

No LLM is called and no API key is needed: the tests cover PDF text extraction
and the Pydantic models / output parsing that the LangChain chains rely on.
"""

import json
from pathlib import Path

import pytest
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import ValidationError

from claims_denial_groq_llama import (
    ClaimData,
    DenialAnalysis,
    PDFParser,
    PDFValidationResult,
)

SAMPLE_PDF = Path(__file__).resolve().parent.parent / "samples" / "sample_denial_letter.pdf"


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def test_sample_pdf_exists():
    assert SAMPLE_PDF.is_file(), "Run `python samples/make_sample_pdf.py` to create it"


def test_extracts_key_fields_from_sample_pdf():
    with SAMPLE_PDF.open("rb") as fh:
        text = PDFParser.extract_text_from_pdf(fh)

    for expected in [
        "NOTICE OF CLAIM DENIAL",
        "SAMPLE-2026-000123",
        "Jane Sample",
        "72148",
        "M54.16",
        "Prior authorization was required",
    ]:
        assert expected in text


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

def _claim_kwargs(**overrides):
    data = dict(
        claim_number="SAMPLE-2026-000123",
        patient_name="Jane Sample",
        service_date="2026-09-22",
        billed_amount=1850.0,
        cpt_codes="72148",
        diagnosis="M54.16",
        denial_text="Prior authorization was required and was not obtained.",
    )
    data.update(overrides)
    return data


def test_claim_data_payer_is_optional():
    claim = ClaimData(**_claim_kwargs())
    assert claim.payer_name is None


def test_claim_data_coerces_numeric_string_amount():
    claim = ClaimData(**_claim_kwargs(billed_amount="1850.00"))
    assert claim.billed_amount == pytest.approx(1850.0)


def test_claim_data_rejects_missing_required_field():
    kwargs = _claim_kwargs()
    del kwargs["claim_number"]
    with pytest.raises(ValidationError):
        ClaimData(**kwargs)


# ---------------------------------------------------------------------------
# Output parsing (what the chains do with the LLM's JSON)
# ---------------------------------------------------------------------------

def test_parses_denial_analysis_json():
    llm_output = json.dumps({
        "category": "authorization",
        "confidence": 0.92,
        "root_cause": "Prior authorization not obtained for MRI.",
        "key_findings": ["CARC 197", "No precertification on file"],
        "required_documents": ["Medical records", "Retro-authorization request"],
        "suggested_actions": ["Request retro authorization", "File appeal"],
        "success_probability": "Medium",
    })
    result = PydanticOutputParser(pydantic_object=DenialAnalysis).parse(llm_output)

    assert result.category == "authorization"
    assert result.success_probability == "Medium"
    assert len(result.required_documents) == 2


def test_parses_validation_result_wrapped_in_markdown():
    # LLMs often wrap JSON in a ```json fence; the parser must still handle it.
    llm_output = "```json\n" + json.dumps({
        "is_denial_letter": False,
        "confidence": 0.95,
        "detected_document_type": "Lab Report",
        "reasoning": "Contains test results, no denial language.",
        "key_indicators": ["Reference ranges", "Specimen ID"],
    }) + "\n```"
    result = PydanticOutputParser(pydantic_object=PDFValidationResult).parse(llm_output)

    assert result.is_denial_letter is False
    assert result.detected_document_type == "Lab Report"
