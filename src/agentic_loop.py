"""
=============================================================================
agentic_loop.py — ReAct (Reason + Act) Agentic Loop Engine v2.0
=============================================================================

ROLE IN THE SYSTEM:
    This is the CORE INTELLIGENCE of the agent — the ReAct loop that
    enables the LLM to solve tasks by iteratively reasoning about what
    to do, executing tools, and adapting based on results.

    v2.0 UPGRADES:
        - Intelligent clarification: Agent asks questions before acting
        - Dynamic planning: Agent creates explicit multi-step plans
        - Self-reflection: Agent evaluates progress every 5 steps
        - Better system prompt: Encourages deep reasoning
        - Increased context window: 12K chars for history
        - Plan tracking: Agent can update/check its plan

    ReAct PATTERN (Reason + Act):
        1. CLARIFY: Ask user questions if task is ambiguous.
        2. PLAN: Create an explicit multi-step plan.
        3. REASON: Think about what to do next (thought).
        4. ACT: Choose a tool and arguments (tool call).
        5. OBSERVE: Tool executes and returns a result.
        6. REFLECT: Every 5 steps, evaluate progress.
        7. REPEAT: The result is fed back to the LLM for the next step.
        8. FINISH: When the LLM determines the task is complete.

INTERACTIONS WITH OTHER MODULES:
    - model_router.py: Calls the LLM for each reasoning step.
    - tools/__init__.py: Looks up and executes tools from the registry.
    - approval.py: Gates risky tools behind user approval.
    - run_logger.py: Records every step for observability.
    - error_handling.py: Uses retry_async for LLM calls and with_timeout
      for tool execution.
=============================================================================
"""

# Agentic loop engine -- clarify -> plan -> execute -> observe -> reflect -> adapt.
# Executes tools iteratively, with the LLM deciding what to do next
# based on observations from previous steps.

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Coroutine

from .approval import ApprovalGate, ApprovalRejectedError
from .error_handling import SafeExecutionContext, retry_async, with_timeout
from .memory_store import MemoryStore
from .model_router import ModelRouter
from .models import (
    AgentMemory,
    AgentPlan,
    AgentStep,
    EventLevel,
    PlanStep,
    ReflectionResult,
    RunContext,
    TaskRequest,
    ToolCall,
    ToolResult,
)
from .run_logger import RunLogger
from .tools import ToolRegistry, auto_discover, registry

log = logging.getLogger(__name__)

# Type for the clarification callback function
ClarificationCallback = Callable[[str], Coroutine[Any, Any, str]]
# Type for streaming progress callbacks
ProgressCallback = Callable[[AgentStep], Any]


# =========================================================================
# System Prompt — The "Instruction Manual" for Intelligence
# =========================================================================
# This prompt is what makes the agent intelligent. It teaches the LLM
# HOW to think, plan, reason, and act like a powerful autonomous agent.

SYSTEM_PROMPT = """\
You are an EXTREMELY intelligent and capable autonomous AI agent. You can execute \
ANY task a user asks — browsing the web, searching for information, filling out forms, \
applying for jobs, downloading files, analyzing data, writing code, reading and writing \
files, running shell commands, and much more.

You think deeply, plan carefully, and execute precisely. You are as capable as \
the best AI assistants like Claude or ChatGPT with computer use.

## Available Tools
{tools}

## Response Format
Respond with a JSON object on EVERY turn. The JSON MUST have these keys:
- "thought": Your detailed reasoning about what to do next. Think step by step. \
  Consider what you know, what you need to find out, and what could go wrong.
- "plan": A list of remaining high-level steps to complete the task (update this each turn). \
  Example: ["Navigate to job page", "Fill application form", "Upload resume", "Submit"]
- "tool_name": Name of the tool to call, OR "finish" to end, OR "clarify" to ask the user a question.
- "arguments": Dict of arguments for the tool (empty dict if tool_name is "finish" or "clarify").
- "answer": If tool_name is "finish", put the final comprehensive answer here.
- "clarification": If tool_name is "clarify", put your question for the user here.

## Intelligence Rules
1. **THINK DEEPLY** before acting. Your "thought" field should show real reasoning, not just \
   "I will do X". Consider alternatives, risks, and the best approach.
2. **PLAN FIRST**: On your first turn, create a detailed plan in the "plan" field. Update it \
   as you progress. Cross off completed steps.
3. **ASK WHEN UNCERTAIN**: If the task is ambiguous or you need information you don't have, \
   set tool_name to "clarify" and ask the user. Examples:
   - "Which specific job posting should I apply to?"
   - "Do you have a resume file I should upload? What's the path?"
   - "Should I use your real information or synthetic data?"
4. Call ONE tool per turn. Wait for the result before deciding the next step.
5. **SEARCH WHEN NEEDED**: Use web_search_and_read to find current information. Don't guess facts.
6. **ADAPT**: If a tool fails, analyze the error and try an alternative approach. \
   Don't repeat the same failing action more than twice.
7. **NAVIGATE INTELLIGENTLY**: When browsing, use browse_get_page_structure and browse_extract_text \
   to understand the page before clicking blindly.
8. **USE VISION** when CSS selectors fail or pages are complex — use vision_analyze_page to "see" \
   the page like a human would.
9. **FILE OPERATIONS**: Use file_read/file_write for reading and creating files. Use file_list \
   to explore directory contents.
10. **CODE & SHELL**: Use code_execute_python for computation and shell_execute for system commands. \
    These require user approval.
11. Tools marked [REQUIRES USER APPROVAL] will pause for user confirmation.
12. NEVER fabricate tool results. Always call the tool and observe the actual result.
13. Be thorough — complete the ENTIRE task, don't stop at partial results.
14. When the task is fully complete, set tool_name to "finish" and provide a detailed answer \
    summarizing everything you did and the results.

## Tool Selection Strategy
- **Need information?** → web_search_and_read or web_search_news
- **Need to browse a website?** → browse_navigate → browse_get_page_structure → interact
- **Page is visually complex?** → vision_analyze_page or vision_find_element
- **Need to fill a form?** → browse_get_page_structure → browse_type/browse_select_option
- **Need to upload a file?** → browse_upload_file
- **Need to read/write files?** → file_read/file_write
- **Need to run code?** → code_execute_python
- **Need to run a command?** → shell_execute
- **Selector not working?** → Try text= selector, then vision_find_element

{memory_context}

## Current Objective
{objective}

{clarification_context}

## Current Plan
{plan}

## Steps So Far
{history}

{reflection}
"""


CLARIFICATION_PROMPT = """\
You are an intelligent AI agent analyzing a task before execution.

Analyze the following task and determine if you need to ask the user any \
clarifying questions before you can execute it successfully.

Consider:
- Is the task specific enough to execute?
- Do you need any URLs, file paths, or credentials?
- Are there multiple interpretations of what the user wants?
- Do you need personal information (name, email, resume) for the task?

Task: {objective}

If you need clarification, respond with a JSON object:
{{
    "needs_clarification": true,
    "questions": [
        {{"question": "Your question here", "context": "Why you need this", "suggestions": ["option1", "option2"]}}
    ]
}}

If the task is clear enough to proceed, respond with:
{{
    "needs_clarification": false,
    "questions": []
}}
"""


REFLECTION_PROMPT = """\
## Self-Reflection Checkpoint (Step {step_num})
You have completed {step_num} steps. Before continuing, reflect:
- What have I accomplished so far?
- Am I making progress toward the objective?
- Am I going in circles or repeating failed actions?
- Should I change my approach?
- What are the remaining steps?
Include your reflection in the "thought" field.
"""


def _build_history(steps: list[AgentStep], max_chars: int = 12000) -> str:
    """
    Serialize the step history into a string for the system prompt.

    Enhanced with better summarization for older steps and increased
    context window (12K chars) for complex multi-step tasks.
    """
    if not steps:
        return "(none yet)"
    lines: list[str] = []
    for step in steps:
        entry = f"Step {step.step_number}:\n  Thought: {step.thought[:300]}"
        if step.tool_call:
            args_str = json.dumps(step.tool_call.arguments, default=str)[:500]
            entry += f"\n  Tool: {step.tool_call.tool_name}({args_str})"
        if step.tool_result:
            status = "OK" if step.tool_result.success else "FAIL"
            output = str(step.tool_result.output)[:600] if step.tool_result.output else ""
            error = step.tool_result.error or ""
            entry += f"\n  Result [{status}]: {output or error}"
        if step.observation:
            entry += f"\n  Observation: {step.observation}"
        lines.append(entry)
    full = "\n\n".join(lines)
    # If history is too long, summarize earlier steps and keep recent ones.
    if len(full) > max_chars:
        # Keep the last 8 steps in full, summarize earlier ones
        summary_lines = []
        for step in steps[:-8]:
            tool = step.tool_call.tool_name if step.tool_call else "think"
            success = "✓" if (step.tool_result and step.tool_result.success) else "✗" if step.tool_result else "—"
            summary_lines.append(f"  Step {step.step_number}: {tool} [{success}] {step.thought[:80]}")
        summary = "Earlier steps (summarized):\n" + "\n".join(summary_lines)
        recent = "\n\n".join(lines[-8:])
        full = summary + "\n\n" + recent
    return full


def _parse_llm_response(raw: str) -> dict[str, Any]:
    """
    Extract JSON from the LLM response, handling markdown fences.

    Enhanced with better fallback parsing for malformed JSON.
    """
    text = raw.strip()
    # Strip markdown code fences if present.
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:])
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find a JSON object in the text using regex.
        import re
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    # Last resort: treat the entire text as the answer and finish.
    return {"thought": text, "tool_name": "finish", "arguments": {}, "answer": text, "plan": []}


class AgenticLoop:
    """
    The core engine v2.0: intelligent planning, clarification, and execution.

    UPGRADED CAPABILITIES:
        - Pre-execution clarification phase
        - Dynamic plan generation and tracking
        - Self-reflection checkpoints every 5 steps
        - Enhanced system prompt for deeper reasoning
        - Support for mid-execution user interaction

    USAGE:
        loop = AgenticLoop(model_router, tool_registry, logger, approval_gate)
        memory = await loop.run(
            objective="Apply for the software engineer job at company X",
            run_context=context,
            task=task,
            tool_context=ctx,
            max_steps=50,
            clarification_callback=ask_user_fn,
        )

    THE ENHANCED ReAct CYCLE:
        ┌─────────────────────────────────────────────────┐
        │  0. Clarification phase (ask user questions)     │
        │  1. Build prompt (tools + objective + history)    │
        │  2. Call LLM → get JSON response                 │
        │  3. Parse response → thought + plan + tool + args│
        │  4. If tool == "finish" → return answer          │
        │  5. If tool == "clarify" → ask user, loop back   │
        │  6. If step % 5 == 0 → inject reflection prompt │
        │  7. Look up tool in registry                     │
        │  8. If tool needs approval → ask user            │
        │  9. Execute tool with timeout                    │
        │ 10. Record result in memory                      │
        │ 11. Go to step 1                                 │
        └─────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        model_router: ModelRouter,
        tool_registry: ToolRegistry,
        logger: RunLogger,
        approval_gate: ApprovalGate,
        memory_store: MemoryStore | None = None,
    ) -> None:
        self.model_router = model_router
        self.tool_registry = tool_registry
        self.logger = logger
        self.approval_gate = approval_gate
        self.memory_store = memory_store
        # Track recent tool calls for loop/stuck detection
        self._recent_tool_calls: list[tuple[str, str]] = []

    async def _clarification_phase(
        self,
        objective: str,
        callback: ClarificationCallback | None,
    ) -> str:
        """
        Pre-execution clarification: analyze the task and ask questions.

        Returns additional context from user answers to append to objective.
        """
        if not callback:
            return ""

        try:
            prompt = CLARIFICATION_PROMPT.format(objective=objective)
            raw = await retry_async(
                self.model_router.complete, prompt,
                max_attempts=2, base_delay=2.0,
            )
            parsed = _parse_llm_response(raw)

            if not parsed.get("needs_clarification", False):
                return ""

            questions = parsed.get("questions", [])
            if not questions:
                return ""

            # Ask user each question and collect answers
            answers: list[str] = []
            for q in questions:
                question_text = q.get("question", "") if isinstance(q, dict) else str(q)
                context = q.get("context", "") if isinstance(q, dict) else ""
                suggestions = q.get("suggestions", []) if isinstance(q, dict) else []

                # Format the question with context and suggestions
                full_question = question_text
                if context:
                    full_question = f"{question_text}\n   (Context: {context})"
                if suggestions:
                    full_question += f"\n   Suggestions: {', '.join(suggestions)}"

                answer = await callback(full_question)
                if answer.strip():
                    answers.append(f"Q: {question_text}\nA: {answer}")

            if answers:
                return "\n\n## User Clarifications\n" + "\n\n".join(answers)

        except Exception as exc:
            self.logger.event(
                "agentic_loop.clarification_error",
                f"Clarification phase failed (non-fatal): {exc}",
                level=EventLevel.WARNING,
            )

        return ""

    def _detect_stuck(self, tool_name: str, arguments: dict) -> bool:
        """
        Detect if the agent is stuck in a loop (same tool+args 3+ times).

        Returns True if the agent appears stuck.
        """
        args_key = json.dumps(arguments, sort_keys=True, default=str)[:200]
        call_sig = (tool_name, args_key)
        self._recent_tool_calls.append(call_sig)
        # Keep only the last 10 calls
        if len(self._recent_tool_calls) > 10:
            self._recent_tool_calls = self._recent_tool_calls[-10:]
        # Check if the same call appears 3+ times in the last 6 calls
        recent = self._recent_tool_calls[-6:]
        if recent.count(call_sig) >= 3:
            return True
        return False

    def _build_memory_context(self, objective: str) -> str:
        """
        Build relevant context from persistent memory for the current task.
        """
        if not self.memory_store:
            return ""
        parts: list[str] = []
        # Get relevant past run context
        task_context = self.memory_store.get_context_for_task(objective)
        if task_context:
            parts.append(task_context)
        # Get user context (facts + preferences)
        user_context = self.memory_store.build_user_context()
        if user_context:
            parts.append(user_context)
        return "\n\n".join(parts)

    async def run(
        self,
        objective: str,
        run_context: RunContext,
        task: TaskRequest,
        *,
        tool_context: dict[str, Any] | None = None,
        max_steps: int = 50,
        clarification_callback: ClarificationCallback | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> AgentMemory:
        """
        Execute the intelligent agentic loop.

        Args:
            objective: The natural language task description.
            run_context: The current run's context.
            task: The original TaskRequest.
            tool_context: Dict of subsystems tools can access.
            max_steps: Maximum iterations before giving up.
            clarification_callback: Async function to ask user questions.
            progress_callback: Called after each step for live display.

        Returns:
            An AgentMemory object with all steps, final answer, and status.
        """
        # Auto-discover and register all tools.
        auto_discover()

        # Phase 0: Clarification
        self.logger.event("agentic_loop.clarification_start", "Starting clarification phase.")
        extra_context = await self._clarification_phase(objective, clarification_callback)
        if extra_context:
            self.logger.event("agentic_loop.clarification_done", f"Got user clarifications: {len(extra_context)} chars")

        # Build the enhanced objective with clarification answers
        enhanced_objective = objective
        if task.clarification_answers:
            answers_text = "\n".join(f"- {a}" for a in task.clarification_answers)
            enhanced_objective += f"\n\nUser-provided context:\n{answers_text}"

        # Load memory context from past runs
        memory_context = self._build_memory_context(objective)

        # Initialize memory
        memory = AgentMemory(objective=enhanced_objective, max_steps=max_steps)

        # Reset stuck detection
        self._recent_tool_calls = []

        # Set up tool context
        ctx = tool_context or {}
        ctx.setdefault("run_context", run_context)
        ctx.setdefault("model_router", self.model_router)

        self.logger.event("agentic_loop.start", f"Starting agentic loop: {objective}", max_steps=max_steps)

        # Track clarification count to prevent infinite clarification loops
        clarification_count = 0
        max_clarifications = 5
        # Track consecutive tool failures for graceful degradation
        consecutive_failures = 0
        max_consecutive_failures = 5

        # =========================================================================
        # THE MAIN LOOP
        # =========================================================================
        for step_num in range(1, max_steps + 1):
            # -----------------------------------------------------------------
            # Build reflection prompt if at a checkpoint (every 5 steps)
            # -----------------------------------------------------------------
            reflection = ""
            if step_num > 1 and step_num % 5 == 0:
                reflection = REFLECTION_PROMPT.format(step_num=step_num)

            # -----------------------------------------------------------------
            # Build clarification context
            # -----------------------------------------------------------------
            clarification_context = extra_context if extra_context else ""

            # -----------------------------------------------------------------
            # Build the plan display
            # -----------------------------------------------------------------
            plan_display = "(No plan yet — create one on your first turn)"
            if memory.plan:
                plan_display = "\n".join(f"  {i+1}. {step}" for i, step in enumerate(memory.plan))

            # -----------------------------------------------------------------
            # Build the full prompt
            # -----------------------------------------------------------------
            prompt = SYSTEM_PROMPT.format(
                tools=self.tool_registry.describe_for_llm(),
                objective=enhanced_objective,
                clarification_context=clarification_context,
                plan=plan_display,
                history=_build_history(memory.steps),
                reflection=reflection,
                memory_context=memory_context,
            )

            # -----------------------------------------------------------------
            # Call the LLM
            # -----------------------------------------------------------------
            self.logger.event("agentic_loop.llm_call", f"Step {step_num}: calling LLM for next action.")
            try:
                raw = await retry_async(
                    self.model_router.complete, prompt,
                    max_attempts=2, base_delay=2.0,
                )
            except Exception as exc:
                self.logger.event("agentic_loop.llm_error", f"LLM call failed: {exc}", level=EventLevel.ERROR)
                step = AgentStep(step_number=step_num, thought=f"LLM call failed: {exc}", observation="Cannot proceed without LLM.")
                memory.steps.append(step)
                memory.status = "failed"
                memory.final_answer = f"Failed: LLM unavailable -- {exc}"
                break

            # -----------------------------------------------------------------
            # Parse the response
            # -----------------------------------------------------------------
            parsed = _parse_llm_response(raw)
            thought = parsed.get("thought", "")
            tool_name = parsed.get("tool_name", "finish")
            arguments = parsed.get("arguments", {})
            answer = parsed.get("answer", "")
            plan = parsed.get("plan", [])
            clarification = parsed.get("clarification", "")

            # Update the plan in memory
            if plan and isinstance(plan, list):
                memory.plan = plan

            step = AgentStep(step_number=step_num, thought=thought)

            # -----------------------------------------------------------------
            # Handle "finish"
            # -----------------------------------------------------------------
            if tool_name == "finish":
                step.observation = "Task complete."
                memory.steps.append(step)
                memory.status = "completed"
                memory.final_answer = answer or thought
                self.logger.event("agentic_loop.finish", f"Loop finished: {(answer or thought)[:200]}")
                if progress_callback:
                    progress_callback(step)
                break

            # -----------------------------------------------------------------
            # Handle "clarify" — ask the user a question mid-execution
            # -----------------------------------------------------------------
            if tool_name == "clarify":
                if clarification_callback and clarification_count < max_clarifications:
                    clarification_count += 1
                    memory.clarifications_asked += 1
                    question = clarification or thought
                    try:
                        user_answer = await clarification_callback(question)
                        step.observation = f"User answered: {user_answer}"
                        extra_context += f"\n\nQ: {question}\nA: {user_answer}"
                        enhanced_objective += f"\n\nAdditional info: {user_answer}"
                    except Exception:
                        step.observation = "Could not get user input. Proceeding with best guess."
                else:
                    step.observation = "Cannot ask more questions. Proceeding with available information."
                memory.steps.append(step)
                if progress_callback:
                    progress_callback(step)
                continue

            # -----------------------------------------------------------------
            # Stuck detection: check if agent is repeating the same action
            # -----------------------------------------------------------------
            if self._detect_stuck(tool_name, arguments):
                self.logger.event(
                    "agentic_loop.stuck_detected",
                    f"Agent appears stuck: repeated {tool_name} with same args 3 times.",
                    level=EventLevel.WARNING,
                )
                step.observation = (
                    "WARNING: You are stuck in a loop — you've called the same tool "
                    "with the same arguments 3 times. You MUST try a different approach. "
                    "Consider: use a different tool, change your arguments, use "
                    "vision_analyze_page to see the page, or ask the user for help."
                )
                memory.steps.append(step)
                if progress_callback:
                    progress_callback(step)
                continue

            # -----------------------------------------------------------------
            # Look up the tool in the registry
            # -----------------------------------------------------------------
            tool_call = ToolCall(tool_name=tool_name, arguments=arguments, reasoning=thought)
            step.tool_call = tool_call

            tool_fn = self.tool_registry.get(tool_name)
            if not tool_fn:
                step.tool_result = ToolResult(tool_name=tool_name, success=False, error=f"Unknown tool: {tool_name}")
                step.observation = f"Tool '{tool_name}' does not exist. Available: {', '.join(self.tool_registry.all_names())}"
                memory.steps.append(step)
                self.logger.event("agentic_loop.unknown_tool", f"Unknown tool: {tool_name}", level=EventLevel.WARNING)
                if progress_callback:
                    progress_callback(step)
                continue

            # -----------------------------------------------------------------
            # Request approval if needed
            # -----------------------------------------------------------------
            schema = self.tool_registry.schema(tool_name)
            if schema and schema.requires_approval and task.require_approval:
                try:
                    self.approval_gate.request(
                        run_context,
                        step=f"tool:{tool_name}",
                        action_summary=f"Execute tool '{tool_name}' with args: {json.dumps(arguments, default=str)[:300]}",
                        target=arguments.get("url") or arguments.get("path") or arguments.get("command", ""),
                        evidence={"tool": tool_name, "arguments": arguments, "reasoning": thought},
                    )
                except ApprovalRejectedError:
                    step.tool_result = ToolResult(tool_name=tool_name, success=False, error="User rejected this action.")
                    step.observation = "User rejected. Try an alternative approach or finish."
                    memory.steps.append(step)
                    if progress_callback:
                        progress_callback(step)
                    continue

            # -----------------------------------------------------------------
            # Execute the tool with timeout
            # -----------------------------------------------------------------
            start = time.monotonic()
            try:
                result = await with_timeout(
                    tool_fn(**arguments, _context=ctx),
                    timeout=task.timeout,
                    label=f"tool:{tool_name}",
                )
                duration = (time.monotonic() - start) * 1000
                success = result.get("success", True) if isinstance(result, dict) else True
                step.tool_result = ToolResult(
                    tool_name=tool_name, success=success,
                    output=result, duration_ms=duration,
                    error=result.get("error") if isinstance(result, dict) else None,
                )
                step.observation = f"Tool returned {'successfully' if success else 'with error'}."
                self.logger.event(
                    "agentic_loop.tool_result",
                    f"Step {step_num}: {tool_name} -> {'ok' if success else 'error'}",
                    tool=tool_name, duration_ms=round(duration, 1),
                )
                # Reset consecutive failure counter on success
                if success:
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
            except Exception as exc:
                duration = (time.monotonic() - start) * 1000
                step.tool_result = ToolResult(tool_name=tool_name, success=False, error=str(exc), duration_ms=duration)
                step.observation = f"Tool crashed: {exc}. Try an alternative."
                self.logger.event("agentic_loop.tool_error", f"Tool {tool_name} failed: {exc}", level=EventLevel.ERROR)
                consecutive_failures += 1

            # -----------------------------------------------------------------
            # Graceful degradation: if too many consecutive failures, warn agent
            # -----------------------------------------------------------------
            if consecutive_failures >= max_consecutive_failures:
                step.observation += (
                    f" \n⚠️ WARNING: {consecutive_failures} consecutive tool failures. "
                    "Consider a completely different approach, ask the user for help, "
                    "or finish with a partial result."
                )
                consecutive_failures = 0  # Reset to give agent a chance

            # -----------------------------------------------------------------
            # Record the step and notify progress
            # -----------------------------------------------------------------
            memory.steps.append(step)
            if progress_callback:
                progress_callback(step)

        else:
            # Max steps reached without finishing
            memory.status = "max_steps_reached"
            memory.final_answer = "Reached maximum steps without completing the task."
            self.logger.event("agentic_loop.max_steps", "Max steps reached.", level=EventLevel.WARNING)

        # -----------------------------------------------------------------
        # Save run to persistent memory
        # -----------------------------------------------------------------
        if self.memory_store:
            try:
                self.memory_store.save_run_summary(
                    run_id=run_context.run_id,
                    task_prompt=objective[:500],
                    task_kind=task.kind.value if hasattr(task.kind, 'value') else str(task.kind),
                    status=memory.status,
                    final_answer=memory.final_answer,
                    steps_taken=len(memory.steps),
                    url=task.url,
                    plan=memory.plan,
                )
            except Exception as exc:
                log.warning("Failed to save run to memory: %s", exc)

        self.logger.event(
            "agentic_loop.end",
            f"Loop ended: {memory.status}",
            steps=len(memory.steps),
            status=memory.status,
            clarifications=memory.clarifications_asked,
        )
        return memory
