"""
=============================================================================
llm_tool.py â€” LLM Sub-Query Tool for the Agentic Loop
=============================================================================

ROLE IN THE SYSTEM:
    This module registers 1 LLM tool:

    1. llm_ask: Ask the LLM a focused sub-question with optional context.

    This tool enables "meta-reasoning" â€” the LLM can ask itself questions
    to summarize data, analyze content, or transform text. It's like
    giving the agent a "thinking" capability.

INTERACTIONS WITH OTHER MODULES:
    - tools/__init__.py: @register_tool registers the function.
    - model_router.py: Uses model_router.complete() for the LLM call.
    - agentic_loop.py: LLM selects this tool for analysis tasks.

LEARNING NOTES:
    - This is a "tool that calls the LLM" â€” the agent uses one LLM call
      to answer a focused question, keeping the main conversation clean.
    - context_text is truncated to 3000 chars to prevent token overflow.
    - The model router handles provider failover transparently.
=============================================================================
"""



from __future__ import annotations

from typing import Any

from ..models import RiskLevel, ToolParameter
from . import register_tool


@register_tool(
    name="llm_ask",
    description="Ask the LLM a focused sub-question and get an answer. Useful for summarizing, analyzing, or transforming data.",
    parameters=[
        ToolParameter(name="question", description="The question to ask.", type="string"),
        ToolParameter(name="context_text", description="Extra context to include.", type="string", required=False, default=""),
    ],
    risk_level=RiskLevel.LOW,
    category="llm",
)
async def llm_ask(question: str, context_text: str = "", *, _context: dict[str, Any]) -> dict[str, Any]:
    """
    Ask the LLM a focused sub-question.

    USE CASES:
        - Summarize a long document.
        - Extract specific information from text.
        - Transform data format (e.g., list â†’ table).
        - Analyze code or configuration.

    WHY A TOOL?
        The main agentic loop has a long conversation history. Using
        llm_ask for focused questions keeps the main context clean
        and lets the LLM concentrate on the specific sub-task.
    """
    model_router = _context.get("model_router")
    if not model_router:
        return {"success": False, "error": "No model router available."}
    prompt = question
    if context_text:
        # Truncate context to prevent token overflow.
        prompt = f"Context:\n{context_text[:3000]}\n\nQuestion: {question}"
    try:
        answer = await model_router.complete(prompt)
        return {"success": True, "answer": answer}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


# =============================================================================
# END-OF-FILE SUMMARY
# =============================================================================
# KEY TAKEAWAYS:
#   1. One LLM tool: llm_ask for focused sub-questions.
#   2. Enables "meta-reasoning" â€” the LLM asks itself questions.
#   3. Context truncation (3000 chars) prevents token overflow.
#   4. model_router.complete() handles provider failover transparently.
#   5. Keeps main conversation context clean by offloading analysis.
#
# HOW IT FITS THE BIGGER SYSTEM:
#   agentic_loop â†’ LLM selects "llm_ask" â†’ model_router.complete() â†’
#   focused answer returned to the main loop.
#
# IMPROVEMENT SUGGESTIONS:
#   - Add llm_summarize (specialized for document summarization).
#   - Add llm_extract (structured data extraction from text).
#   - Add streaming support for long answers.
# =============================================================================

