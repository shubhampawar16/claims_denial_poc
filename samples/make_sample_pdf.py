"""
Generate samples/sample_denial_letter.pdf - a FICTIONAL claims denial letter for demos and tests.

All names, IDs and the payer are made up. No third-party libraries are needed:
the script writes a minimal single-page PDF using the built-in Helvetica font.

Usage:
    python samples/make_sample_pdf.py
"""

from pathlib import Path

LETTER_LINES = [
    ("B", "Example Health Plan (FICTIONAL SAMPLE)"),
    ("", "Claims Department, PO Box 0000, Sampletown, ST 00000"),
    ("", ""),
    ("", "Date: October 14, 2026"),
    ("", ""),
    ("", "Riverside Sample Medical Group"),
    ("", "Attn: Billing Office"),
    ("", ""),
    ("B", "NOTICE OF CLAIM DENIAL"),
    ("", ""),
    ("", "Claim Number: SAMPLE-2026-000123"),
    ("", "Patient Name: Jane Sample"),
    ("", "Member ID: XSM000000001"),
    ("", "Date of Service: 09/22/2026"),
    ("", "Billed Amount: $1,850.00"),
    ("", "Procedure (CPT): 72148 - MRI lumbar spine without contrast"),
    ("", "Diagnosis (ICD-10): M54.16 - Radiculopathy, lumbar region"),
    ("", ""),
    ("B", "Reason for Denial"),
    ("", "This claim has been denied. Prior authorization was required for the"),
    ("", "advanced imaging service listed above and was not obtained before the"),
    ("", "date of service. Claim Adjustment Reason Code (CARC) 197: Precertification/"),
    ("", "authorization/notification absent. Amount denied: $1,850.00."),
    ("", "Amount paid: $0.00."),
    ("", ""),
    ("B", "Your Appeal Rights"),
    ("", "You may request a reconsideration of this decision within 180 days of the"),
    ("", "date of this notice. Please include a copy of this letter, the relevant"),
    ("", "medical records, and any documentation supporting medical necessity or"),
    ("", "retroactive authorization."),
    ("", ""),
    ("", "Sincerely,"),
    ("", "Claims Review Unit, Example Health Plan"),
    ("", ""),
    ("", "THIS IS A FICTIONAL DOCUMENT CREATED FOR SOFTWARE TESTING ONLY."),
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(lines) -> bytes:
    """Build a one-page US Letter PDF with one text line per entry."""
    stream_parts = ["BT", "14 TL", "72 740 Td"]
    for style, text in lines:
        font = "/F2 11 Tf" if style == "B" else "/F1 11 Tf"
        stream_parts.append(f"{font} ({_escape(text)}) Tj T*")
    stream_parts.append("ET")
    stream = "\n".join(stream_parts).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{xref_at}\n%%EOF\n".encode()
    return bytes(out)


if __name__ == "__main__":
    target = Path(__file__).with_name("sample_denial_letter.pdf")
    target.write_bytes(build_pdf(LETTER_LINES))
    print(f"Wrote {target}")
