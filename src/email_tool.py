"""
=============================================================================
email_tool.py â€” Email Composition and Sending Tools
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 2 email tools:

    1. email_compose: Create an email draft (does NOT send).
    2. email_send: Send an email via SMTP (CRITICAL risk, requires approval).

    The compose/send split is intentional: compose is safe (no side effects),
    while send is the most dangerous tool in the system (CRITICAL risk).

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers each function.
    - smtplib: Python's built-in SMTP client for sending email.
    - utils.py: write_json for saving draft files.
    - agentic_loop.py: LLM selects these tools for email tasks.

LEARNING NOTES:
    - MIMEMultipart: Email messages have multiple parts (headers, body,
      attachments). MIMEMultipart organizes these parts.
    - MIMEText: Represents the email body with a specific content type.
    - STARTTLS: Upgrades an insecure SMTP connection to TLS encryption.
    - Environment variables for credentials: Never hardcode passwords.
    - CRITICAL risk level: The highest risk â€” extra warnings and confirmation.
=============================================================================
"""



from __future__ import annotations

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="email_compose",
    description="Compose an email draft (does NOT send). Returns the draft for user review.",
    parameters=[
        ToolParameter(name="to", description="Recipient email.", type="string"),
        ToolParameter(name="subject", description="Email subject.", type="string"),
        ToolParameter(name="body", description="Email body text.", type="string"),
        ToolParameter(name="from_addr", description="Sender address.", type="string", required=False, default=""),
    ],
    risk_level=RiskLevel.LOW,
    requires_approval=False,
    category="email",
)
async def email_compose(to: str, subject: str, body: str, from_addr: str = "", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Create an email draft without sending it.

    WHY COMPOSE/SEND SPLIT?
        Compose is safe (no side effects) â€” the LLM can freely draft
        emails for user review. Send requires approval because it's
        irreversible (you can't unsend an email).

    The draft is saved as a JSON file in the run's exports directory
    for later review and potential sending.
    """
    draft = {"to": to, "subject": subject, "body": body, "from": from_addr or "user@localhost"}
    from pathlib import Path
    from ..utils import write_json, new_id
    run_ctx = _context.get("run_context")
    if run_ctx:
        draft_path = Path(run_ctx.exports_dir) / f"email_draft_{new_id('email')}.json"
        write_json(draft_path, draft)
        draft["draft_path"] = str(draft_path)
    return {"success": True, "draft": draft}


@register_tool(
    name="email_send",
    description="Send an email via SMTP. Requires SMTP credentials in environment.",
    parameters=[
        ToolParameter(name="to", description="Recipient.", type="string"),
        ToolParameter(name="subject", description="Subject.", type="string"),
        ToolParameter(name="body", description="Body text.", type="string"),
        ToolParameter(name="smtp_host", description="SMTP host.", type="string", required=False, default="smtp.gmail.com"),
        ToolParameter(name="smtp_port", description="SMTP port.", type="integer", required=False, default="587"),
    ],
    risk_level=RiskLevel.CRITICAL,
    requires_approval=True,
    category="email",
)
async def email_send(to: str, subject: str, body: str, smtp_host: str = "smtp.gmail.com", smtp_port: int = 587, *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Send an email via SMTP with STARTTLS encryption.

    CREDENTIALS:
        Reads from environment variables:
        - SMTP_USERNAME: SMTP login username.
        - SMTP_PASSWORD: SMTP login password.
        - SMTP_FROM: Sender address (defaults to SMTP_USERNAME).

    WHY CRITICAL RISK?
        Sending email is irreversible and can cause real-world harm
        (spam, phishing, misinformation). The CRITICAL risk level
        triggers extra warnings and requires explicit user approval.

    SMTP FLOW:
        1. Connect to SMTP server (plaintext).
        2. STARTTLS: Upgrade to TLS encryption.
        3. Login with credentials.
        4. Send the message.
        5. Connection closes automatically (context manager).
    """
    import os
    username = os.environ.get("SMTP_USERNAME", "")
    password = os.environ.get("SMTP_PASSWORD", "")
    from_addr = os.environ.get("SMTP_FROM", username)
    if not username or not password:
        return {"success": False, "error": "SMTP_USERNAME and SMTP_PASSWORD env vars not set."}
    msg = MIMEMultipart()
    msg["From"] = from_addr
    msg["To"] = to
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))
    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(username, password)
            server.send_message(msg)
        return {"success": True, "to": to, "subject": subject}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. Two email tools: compose (safe) and send (CRITICAL risk).
#   2. Compose/send split: draft for review, then send with approval.
#   3. SMTP credentials from environment variables (never hardcoded).
#   4. STARTTLS for encrypted email transmission.
#   5. CRITICAL risk level: highest safety tier.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop â†’ LLM selects "email_compose" â†’ draft saved â†’
#   user reviews â†’ LLM selects "email_send" â†’ approval gate â†’ SMTP send.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add attachment support.
#   - Add HTML email support.
#   - Add email template support.
#   - Add send queue with retry.
# =============================================================================

