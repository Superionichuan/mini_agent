"""The think step"""
from ..prompt import build_prompt, load_prompt
from ..parser import parse_response
from ..parser.parse import Parsed
from ...llm.base import LLMError


def think(
    llm,
    goal: str,
    tool_desc: str,
    history: str,
    skills: str = "",
    memory: str = "",
    on_chunk=None,
    prompt_name: str = "agent"
):
    """Run the think step; returns (thought, action, args)

    Args:
        llm: LLM instance
        goal: user goal
        tool_desc: tool descriptions
        history: step history
        skills: skills prompt section
        memory: memory content
        on_chunk: streaming callback on_chunk(text). Used per-delta when the backend
                  supports call_stream; otherwise falls back to a one-shot call.
    """
    template = load_prompt(prompt_name)
    prompt = build_prompt(goal, tool_desc, history, skills=skills, memory=memory, template=template)
    reasoning_parts = []
    if on_chunk is not None and hasattr(llm, "call_stream"):
        def _capture_chunk(text, kind="content"):
            if kind == "reasoning" and text:
                reasoning_parts.append(text)
            try:
                on_chunk(text, kind=kind)
            except TypeError:
                on_chunk(text)
        response = llm.call_stream(prompt, _capture_chunk)
    else:
        response = llm(prompt)
    if isinstance(response, LLMError):        # the call failed: no reply to parse
        return str(response), None, {"error": str(response), "llm_error": True,
                                     "stop": response.reason}
    parsed = parse_response(response)
    thought, action, args = parsed
    if action and not thought and reasoning_parts:
        fallback = " ".join("".join(reasoning_parts).split())
        if len(fallback) > 600:
            fallback = fallback[:597] + "..."
        # keep the parser's result type, so a step read from tool-call markup stays marked
        markup = getattr(parsed, "markup", False)
        parsed = Parsed((fallback, action, args))
        parsed.markup = markup
    return parsed
