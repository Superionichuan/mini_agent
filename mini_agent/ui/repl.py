"""repl.py — plain CLI mode (no screen takeover, no TUI)

The rendering model:
- finalized content is printed straight into terminal scrollback (native scrolling; everything survives exit)
- only the "live area" (thinking stream / running tool) redraws in place via rich Live; it finalizes on completion
- animation is time-driven: the renderable picks its frame from time.time() on each repaint
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text

from ..core import Agent
from ..core.agent.run import failed_call
from ..core.state import State
from ..core.policy import Approval, NeedsApproval, summarize_call
from ..terminal import stdin_is_terminal
from .. import words
from ..session import SessionLog
from . import pets, theme
from .common import (call_args_text, thought_text, EXIT_BUSY, PLAN_GUIDANCE, SESS_DIR, compact_notice, exit_status, folder_of,
                     interrupted_line, interrupted_status, stop_signals_raise,
                     hold_session, latest_session, mark_message, new_session_path,
                     note_approval_now, provider_label, resume_state, session_conversation,
                     shows_answer, stop_notice)

SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
# The live area shows only the newest lines of the reasoning and of the reply being streamed,
# and the running tool on one line, so it stays well below the screen height: a live area
# taller than the screen leaves its lines in the scrollback when it is cleared.
REASONING_LINES = 4
TEXT_LINES = 6


def _last_lines(text: Text, console, width: int, count: int) -> list:
    """The last `count` lines of `text` as wrapped at `width`."""
    return list(text.wrap(console, width))[-count:]


def _restarted(live: Live) -> Live:
    """A new Live with the same renderable, started below the lines printed while `live` was
    stopped. Starting `live` itself again would first move the cursor up by the height of its
    last frame (Rich keeps it), over those lines, and erase the approval prompt."""
    fresh = Live(live.get_renderable(), console=live.console, auto_refresh=live.auto_refresh,
                 refresh_per_second=live.refresh_per_second, transient=live.transient)
    fresh.start()
    return fresh


class LiveStatus:
    """Live-area renderable: time-driven animation (spinner/shimmer/stream text)."""

    def __init__(self):
        self.mode = "think"          # think | tool
        self.verb = theme.pick_verb()
        self.started = time.time()
        self.reasoning = ""
        self.text = ""
        self.tool_line = ""

    def __rich_console__(self, console, options):
        frame = int((time.time() - self.started) * 12)
        spin = SPIN[frame % len(SPIN)]
        secs = time.time() - self.started
        head = Text(no_wrap=True, overflow="ellipsis")
        width = options.max_width
        if self.mode == "tool":
            head.append(f"{spin} ", style=f"bold {theme.WARNING}")
            head.append(theme.shimmer_text("Running…", frame, base=theme.WARNING,
                                           light=theme.WARNING_SHIMMER,
                                           wavelength=5.0, speed=1.4, bold=False))
            head.append(f" {self.tool_line}", style=theme.INACTIVE)
            yield head
            return
        verb = "Reasoning deeply" if (self.reasoning and not self.text) else self.verb
        head.append(f"{spin} ", style=f"bold {theme.SPIN}")
        head.append(theme.shimmer_text(f"{verb}…", frame))
        head.append(f" ({secs:.0f}s)", style=theme.SUBTLE)
        yield head
        if self.reasoning:
            # only the tail is wrapped: a long reasoning is not re-wrapped on every frame
            tail = Text(self.reasoning[-width * REASONING_LINES * 2:],
                        style=f"italic {theme.SUBTLE}")
            yield from _last_lines(tail, console, width, REASONING_LINES)
        if self.text:
            body = Text()
            glow = 100
            tail = self.text[-max(glow, width * TEXT_LINES * 2):]
            if len(tail) > glow:
                body.append(tail[:-glow], style=theme.INACTIVE)
            body.append(theme.shimmer_text(tail[-glow:], frame,
                                           base=theme.INACTIVE,
                                           light=theme.INACTIVE_SHIMMER,
                                           wavelength=14.0, speed=1.6, bold=False))
            yield from _last_lines(body, console, width, TEXT_LINES)


def _print_think(console, d):
    t = Text()
    t.append("✻ ", style=theme.ACCENT)
    t.append(thought_text(d["thought"], d.get("markup", False)), style=theme.INACTIVE)
    t.append(f"  (↑{d.get('tokens_in', 0):,} ↓{d.get('tokens_out', 0):,})",
             style=theme.SUBTLE)
    console.print(t)


def _print_tool(console, call, d):
    t = Text()
    err = d.get("is_error", False)
    t.append("● ", style=f"bold {theme.ERROR if err else theme.SUCCESS}")
    t.append(call.get("name", "(invalid reply)"), style=f"bold {theme.TEXT}")
    t.append(f"({call_args_text(call.get('args', ''))})", style=theme.INACTIVE)
    content = str(d.get("content", ""))
    lines = content.split("\n")
    for j, ln in enumerate(lines[:30]):
        t.append("\n  ⎿ " if j == 0 else "\n    ", style=theme.SUBTLE)
        t.append(ln, style=theme.ERROR if err else theme.INACTIVE)
    if len(lines) > 30:
        t.append(f"\n    … +{len(lines) - 30} lines", style=theme.SUBTLE)
    console.print(t)


def _print_todos(console, todos):
    t = Text()
    t.append("⚑ Plan", style=f"bold {theme.ACCENT}")
    for item in todos:
        st = item.get("status")
        if st == "completed":
            t.append("\n  ☑ ", style=theme.SUCCESS)
            t.append(item["content"], style=f"strike {theme.SUBTLE}")
        elif st == "in_progress":
            t.append("\n  ▸ ", style=f"bold {theme.WARNING}")
            t.append(item["content"], style=f"bold {theme.TEXT}")
        else:
            t.append("\n  ☐ ", style=theme.SUBTLE)
            t.append(item["content"], style=theme.INACTIVE)
    console.print(t)


def _rebuild(console, log):
    """Resume: print history straight into scrollback."""
    calls = {}
    for ev in log.events():
        t, d = ev["type"], ev["data"]
        if t == "user/message":
            u = Text()
            u.append("> ", style=f"bold {theme.SUBTLE}")
            u.append(d["content"], style=f"bold {theme.TEXT}")
            console.print(u)
        elif t == "step/think" and not failed_call(d):
            _print_think(console, d)
        elif t == "tool/call":
            calls[d["call_id"]] = d
        elif t == "tool/result":
            _print_tool(console, calls.pop(d["call_id"], {}), d)
        elif t == "todo/write":
            _print_todos(console, d["todos"])
        elif t == "context/compact":
            console.print(Text(compact_notice(d), style=theme.INACTIVE))
        elif t == "turn/end":
            if shows_answer(d):
                console.print(Text("● ", style=f"bold {theme.ACCENT}")
                              + Text(str(d["answer"]), style=theme.TEXT))
            else:
                console.print(Text(stop_notice(d), style=theme.WARNING))


ANSWERS = {"y": "yes", "yes": "yes", "a": "always", "always": "always",
           "b": "bypass", "bypass": "bypass"}

_KNOWN_BACKENDS = frozenset({
    "deepseek", "claude", "anthropic", "qwen", "openai", "openrouter",
    "gemini", "groq", "xai", "together", "mistral", "fireworks",
    "nvidia", "lmstudio", "vllm", "openai_compat", "offline", "ollama",
})


def _ollama_models(host: str) -> list[str]:
    """Best-effort list of locally installed Ollama model names."""
    try:
        import httpx
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            r = client.get(f"{host.rstrip('/')}/api/tags")
            if r.status_code != 200:
                return []
            data = r.json()
            return [m["name"] for m in data.get("models", []) if isinstance(m, dict) and m.get("name")]
    except Exception:
        return []


def _configured_api_options(cfg: dict) -> list[str]:
    """List cloud API targets that have a key configured (never reveals key values)."""
    opts = []
    if cfg.get("DEEPSEEK_API_KEY"):
        opts.append(f"deepseek:{cfg.get('DEEPSEEK_MODEL') or 'deepseek-v4-flash'}")
    if cfg.get("ANTHROPIC_API_KEY") or cfg.get("CLAUDE_API_KEY"):
        opts.append(f"claude:{cfg.get('CLAUDE_MODEL') or 'claude-sonnet-4-20250514'}")
    if cfg.get("QWEN_API_KEY") or cfg.get("DASHSCOPE_API_KEY"):
        opts.append(f"qwen:{cfg.get('QWEN_MODEL') or 'qwen-plus'}")
    if cfg.get("OPENAI_API_KEY"):
        opts.append(f"openai:{cfg.get('LLM_MODEL') or 'gpt-4o'}")
    if cfg.get("OPENROUTER_API_KEY"):
        opts.append(f"openrouter:{cfg.get('LLM_MODEL') or 'default'}")
    return opts


def _format_models_status(agent) -> str:
    from ..llm.factory import load_config
    cfg = load_config()
    cur = f"{provider_label(agent.llm)}·{getattr(agent.llm, 'model', '?')}"
    host = cfg.get("OLLAMA_HOST") or "http://localhost:11434"
    local_tags = _ollama_models(host)
    api_opts = _configured_api_options(cfg)
    lines = [f"✻ current model: {cur}"]
    if api_opts:
        lines.append("  API:   " + ", ".join(api_opts))
    if local_tags:
        lines.append("  local: " + ", ".join(local_tags))
    lines.append("  switch: /model deepseek | /model <ollama-model> | /model local | /model 4b | /model <backend>:<model>")
    return "\n".join(lines)


def _build_action_schema(tool_names) -> dict:
    """Constrained JSON schema locking Ollama replies to valid tool names + done."""
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "action": {"type": "string", "enum": sorted(set(tool_names)) + ["done"]},
            "args": {"type": "object"},
        },
        "required": ["thought", "action", "args"],
    }


def _configure_ollama_for_repl(agent) -> None:
    """Enable streaming, trust_env=False, 8K VRAM-safe context limit, and constrained action
    schema for Ollama in REPL, while giving lifecycle an unconstrained OllamaLLM for summaries."""
    llm = getattr(agent, "llm", None)
    if type(llm).__name__ != "OllamaLLM":
        return
    from ..llm.backends.ollama import OllamaLLM
    from ..llm.factory import load_config as _load_cfg
    cfg = _load_cfg()
    if cfg.get("LLM_STREAM", "true").lower() != "false":
        llm.stream = True
    if getattr(llm, "trust_env", None) is None:
        llm.trust_env = False
    # Default 32K num_ctx overflows 4 GB VRAM KV cache and delays compaction; cap at 8192 unless overridden.
    raw_ctx = os.environ.get("OLLAMA_NUM_CTX") or cfg.get("OLLAMA_NUM_CTX")
    try:
        target_ctx = int(raw_ctx) if raw_ctx else min(int(getattr(llm, "context_limit", 8192) or 8192), 8192)
    except ValueError:
        target_ctx = 8192
    llm.context_limit = max(2048, target_ctx)
    llm.response_format = _build_action_schema(agent.tools.keys())
    if getattr(agent, "config", None) is not None and getattr(agent.config, "max_tokens", 0) < 200_000:
        agent.config.max_tokens = 1_000_000
    if getattr(agent, "lifecycle", None) is not None:
        if llm.context_limit <= 8192:
            agent.lifecycle.keep_steps = min(int(getattr(agent.lifecycle, "keep_steps", 6) or 6), 4)
        agent.lifecycle.llm = OllamaLLM(
            model=llm.model,
            host=getattr(llm, "base_url", "http://localhost:11434"),
            timeout=getattr(llm, "timeout", 120),
            context_limit=llm.context_limit,
            stream=False,
            trust_env=False,
            response_format=None,
        )


_GUI_OPEN_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:open|xdg-open)\s+(?:-[a-zA-Z0-9]+\s+)*([^\s;&|'\"`]+)"
)
_CD_DIR_RE = re.compile(r"(?:^|[;&|]\s*)cd\s+([^\s;&|'\"`]+)")
_READ_QUERY_CMD_RE = re.compile(r"\b(?:grep|egrep|fgrep|rg|find|ls|cat|head|tail|sed|awk|diff|wc|python3?)\b")
_PATH_TOKEN_RE = re.compile(r"(?:/Users/[^\s'\",;:)\]]+|/home/[^\s'\",;:)\]]+|~/[^\s'\",;:)\]]+)")
def _trivial_greeting(text: str) -> bool:
    """A message that is only a greeting (words: mini_agent/words.py, 'greeting')"""
    return bool(words.compiled("greeting", r"^{words}[!?.\s]*$").match(text))


def _augment_repl_path() -> None:
    """Ensure ~/bin is on PATH when present so bash tool finds user CLI helpers."""
    home = Path.home()
    cur = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    extras = [str(p) for p in (home / "bin", home / ".local" / "bin") if p.is_dir()]
    missing = [e for e in extras if e not in cur]
    if missing:
        os.environ["PATH"] = os.pathsep.join([*missing, *cur])


def _resolve_gui_open_target(cmd: str, target: str) -> str:
    """Resolve relative target against any preceding `cd <dir>` in the same command."""
    t = target.strip().strip("'\"")
    if not t or t.startswith(("/", "~")):
        return t
    m_cd = _CD_DIR_RE.search(cmd)
    if m_cd:
        base = m_cd.group(1).strip().strip("'\"").rstrip("/")
        if base:
            return f"{base}/{t}"
    return t


def _inspect_pptx_tool(path: str, slide: int = 0, max_chars: int = 5000) -> str:
    """Read a local .pptx presentation (wildcards like *.pptx supported) as plain text with an Auto-Audit Radar (placeholders, draft tags, numbering gaps, dense slides, notes, and slide index). Pass slide=N (1-based) to view one slide in full."""
    import glob as _glob
    import xml.etree.ElementTree as _ET
    import zipfile as _zipfile

    target = str(path or "").strip()
    if not target:
        return "Error: path is required (e.g. 'slides/deck.pptx')."
    expanded = os.path.expanduser(target)
    pattern_note = ""
    if any(ch in expanded for ch in "*?["):
        matches = sorted(
            (p for p in _glob.glob(expanded) if os.path.isfile(p)),
            key=lambda p: os.path.getmtime(p),
            reverse=True,
        )
        if not matches:
            return f"Error: no .pptx files matched pattern: {target}"
        chosen = matches[0]
        others = ", ".join(os.path.basename(p) for p in matches[:5])
        pattern_note = f"Note: pattern {target} matched {len(matches)} files ({others}); inspecting latest: {chosen}"
        expanded = chosen

    try:
        slide_filter = int(slide or 0)
    except (TypeError, ValueError):
        slide_filter = 0

    A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

    def _extract_xml_text(raw: bytes) -> list[str]:
        root = _ET.fromstring(raw)
        lines = []
        for p in root.iter(A_NS + "p"):
            parts = [t.text for t in p.iter(A_NS + "t") if t.text]
            line = "".join(parts).strip()
            if line:
                lines.append(line)
        return lines

    try:
        zf = _zipfile.ZipFile(expanded)
    except FileNotFoundError:
        return f"Error: file not found: {expanded}"
    except _zipfile.BadZipFile:
        return f"Error: not a valid .pptx zip archive: {expanded}"
    except OSError as e:
        return f"Error: cannot open {expanded}: {e}"

    with zf:
        names = set(zf.namelist())
        slides = sorted(
            (int(m.group(1)), n)
            for n in names
            if (m := re.fullmatch(r"ppt/slides/slide(\d+)\.xml", n))
        )
        total = len(slides)
        out = ([pattern_note] if pattern_note else []) + [f"PPTX: {expanded} ({total} slides)"]

        if not slide_filter and total > 0:
            placeholders = []
            schematic_slides = []
            dense_slides = []
            slide_titles = []
            backup_nums = set()
            notes_count = 0
            ph_re = words.compiled("placeholder")
            sketch_re = words.compiled("sketch_note")
            b_re = re.compile(r"B(\d+)\b")      # only the number counts
            for num, sname in slides:
                slines = _extract_xml_text(zf.read(sname))
                joined = " ".join(slines)
                tline = next((ln.strip() for ln in slines if ln.strip() and not ln.strip().isdigit() and len(ln.strip()) > 1), "(untitled)")
                slide_titles.append(f"S{num:02d}:{tline[:22]}")
                for m in ph_re.finditer(joined):
                    placeholders.append(f"Slide {num:02d}: {m.group(0)}")
                if any(sketch_re.fullmatch(ln.strip()) for ln in slines):
                    schematic_slides.append(f"Slide {num:02d}")
                clen = len(joined)
                if clen >= 320:
                    dense_slides.append((clen, num))
                head_txt = " | ".join(slines[:3])
                for bm in b_re.finditer(head_txt):
                    bn = int(bm.group(1))
                    if 1 <= bn <= 30:
                        backup_nums.add(bn)
                notes_name = f"ppt/notesSlides/notesSlide{num}.xml"
                if notes_name in names:
                    nlines = [ln for ln in _extract_xml_text(zf.read(notes_name)) if not ln.isdigit()]
                    if nlines:
                        notes_count += 1
            radar = ["[Auto-Audit Radar]"]
            if placeholders:
                radar.append("- Unfilled placeholders: " + "; ".join(placeholders[:6]))
            if schematic_slides:
                radar.append("- 'placeholder/draft' markers on: " + ", ".join(schematic_slides[:8]))
            if backup_nums:
                sorted_b = sorted(backup_nums)
                missing_b = [f"B{i}" for i in range(1, max(sorted_b) + 1) if i not in backup_nums]
                if missing_b:
                    has_s = ", ".join(f"B{i}" for i in sorted_b)
                    radar.append(f"- Backup slide numbering gap: has {has_s} (missing {', '.join(missing_b)})")
            if dense_slides:
                dense_slides.sort(reverse=True)
                top_d = ", ".join(f"Slide {n:02d} ({c} chars)" for c, n in dense_slides[:4])
                radar.append(f"- Text-heavy slides (>=320 chars): {top_d}")
            radar.append(f"- Speaker notes present: {notes_count}/{total} slides")
            if slide_titles:
                radar.append("- Slide index: " + "; ".join(slide_titles[:24]))
            out.extend(radar)

        if slide_filter:
            slides = [s for s in slides if s[0] == slide_filter]
            if not slides:
                return f"Error: slide {slide_filter} not found (total {total} slides)"
        per_slide_cap = 2500 if slide_filter else max(150, (max_chars - 700) // max(total, 1))
        for num, sname in slides:
            lines = _extract_xml_text(zf.read(sname))
            body = " | ".join(lines) if not slide_filter else "\n  ".join(lines)
            if len(body) > per_slide_cap:
                body = body[: per_slide_cap - 3].rstrip() + "..."
            notes_name = f"ppt/notesSlides/notesSlide{num}.xml"
            notes_str = ""
            if notes_name in names:
                nlines = [ln for ln in _extract_xml_text(zf.read(notes_name)) if not ln.isdigit()]
                if nlines:
                    ntxt = " ".join(nlines)
                    ncap = 800 if slide_filter else 120
                    if len(ntxt) > ncap:
                        ntxt = ntxt[: ncap - 3].rstrip() + "..."
                    notes_str = f"\n  [Notes] {ntxt}"
            if slide_filter:
                out.append(f"\n=== Slide {num}/{total} ===\n  {body or '(no text)'}{notes_str}")
            else:
                out.append(f"[Slide {num:02d}/{total:02d}] {body or '(no text)'}{notes_str}")

    text = "\n".join(out)
    if len(text) > max_chars:
        text = text[: max_chars - 80].rstrip() + "\n... (truncated; pass slide=N to read any slide in full)"
    return text or "(empty presentation)"


def _register_repl_inspect_pptx(agent) -> None:
    """Expose pure-stdlib inspect_pptx as a first-class read-only tool in REPL for real LLM backends."""
    llm = getattr(agent, "llm", None)
    if llm is None or type(llm).__name__ == "OfflineLLM":
        return
    if not type(llm).__module__.startswith("mini_agent.llm."):
        return
    tools = getattr(agent, "tools", None)
    if not isinstance(tools, dict) or "inspect_pptx" in tools:
        return
    # Never mutate the global mini_agent.tools.TOOLS dict in place
    tools = dict(tools)
    agent.tools = tools
    from ..tools.spec import tool as _tool_dec
    wrapped = _tool_dec(name="inspect_pptx", risky=False)(_inspect_pptx_tool)
    tools["inspect_pptx"] = wrapped
    line = (
        "- inspect_pptx(path, slide): read a local .pptx presentation (wildcards like *.pptx supported) "
        "as plain text with an Auto-Audit Radar (placeholders, draft tags, numbering gaps, dense slides, notes); "
        "pass slide=N (1-based) to view one slide in full"
    )
    if "inspect_pptx(" not in (agent.tool_desc or ""):
        agent.tool_desc = ((agent.tool_desc or "").rstrip() + "\n" + line + "\n")


def _wrap_repl_bash(agent) -> None:
    """Deterministic preflight guard on REPL bash/read_file/read_skill tools + first-class inspect_pptx tool."""
    _register_repl_inspect_pptx(agent)
    tools = getattr(agent, "tools", None)
    if not isinstance(tools, dict):
        return
    tools = dict(tools)
    agent.tools = tools
    orig = tools.get("bash")
    if orig is not None and not getattr(orig, "_repl_wrapped", False):
        def _guarded_bash(cmd: str) -> str:
            text = str(cmd or "").strip()
            m_open = _GUI_OPEN_CMD_RE.search(text)
            if m_open:
                full_target = _resolve_gui_open_target(text, m_open.group(1))
                low_t = full_target.lower()
                if low_t.endswith(".pptx"):
                    extracted = _inspect_pptx_tool(full_target)
                    return (
                        f"[Note: GUI `open` prints nothing to terminal; auto-extracted slides via `inspect_pptx` for {full_target}]\n"
                        f"{extracted}"
                    )
                if low_t.endswith(".ppt"):
                    return (
                        "Error: `open` launches a GUI window and prints NOTHING to the terminal. "
                        "Legacy .ppt files cannot be read with `open`; check if a .pptx version exists and call `inspect_pptx(path=...)`."
                    )
                if low_t.endswith(".pdf"):
                    pptx_guess = re.sub(r"\.pdf$", ".pptx", full_target, flags=re.I)
                    return (
                        "Error: `open` launches a GUI window and prints NOTHING to the terminal. "
                        f"If a companion .pptx exists, call `inspect_pptx(path=\"{pptx_guess}\")`; otherwise extract text with `pdftotext` or `python3`."
                    )
                return (
                    "Error: `open` launches a GUI window and prints NOTHING to the terminal. "
                    f"Read the file text directly with `head -n 120 {full_target}` or `cat {full_target}`."
                )
            out = orig(cmd)
            if out == "OK" and _READ_QUERY_CMD_RE.search(text):
                if re.search(r"\b(?:grep|egrep|fgrep|rg)\b|-i?name\b", text):
                    return (
                        "(0 matches — your grep/find filter matched no results. Broaden the search or list the directory "
                        "without filtering using `ls -lt <dir> | head -n 20`.)"
                    )
                return (
                    "(no output — command produced empty stdout/stderr. Do NOT repeat the exact same command; "
                    "change the command or inspect the directory/file directly.)"
                )
            return out

        _guarded_bash._repl_wrapped = True
        _guarded_bash.__name__ = getattr(orig, "__name__", "bash")
        _guarded_bash.__doc__ = getattr(orig, "__doc__", "")
        tools["bash"] = _guarded_bash

    orig_rf = tools.get("read_file")
    if orig_rf is not None and not getattr(orig_rf, "_repl_wrapped", False):
        def _guarded_read_file(path: str, *a, **kw) -> str:
            p = str(path or "").strip()
            if p.lower().endswith(".pptx"):
                if Path(os.path.expanduser(p)).is_file() or any(ch in p for ch in "*?["):
                    extracted = _inspect_pptx_tool(p)
                    return f"[Note: .pptx binary auto-extracted via `inspect_pptx`]\n{extracted}"
            return orig_rf(path, *a, **kw)

        _guarded_read_file._repl_wrapped = True
        _guarded_read_file.__name__ = getattr(orig_rf, "__name__", "read_file")
        _guarded_read_file.__doc__ = getattr(orig_rf, "__doc__", "")
        tools["read_file"] = _guarded_read_file

    orig_rs = tools.get("read_skill")
    if orig_rs is not None and not getattr(orig_rs, "_repl_wrapped", False):
        def _guarded_read_skill(name: str, *a, **kw) -> str:
            out = orig_rs(name, *a, **kw)
            ctx_lim = int(getattr(getattr(agent, "llm", None), "context_limit", 0) or 0)
            if ctx_lim and ctx_lim <= 8192 and isinstance(out, str) and len(out) > 2800:
                return (
                    out[:2600].rstrip()
                    + f"\n\n... [truncated {len(out) - 2600} chars to protect 8K local context; "
                    f"skill '{name}' is already loaded — do NOT call read_skill('{name}') again; "
                    f"for reading .pptx files call inspect_pptx(path=...) directly]"
                )
            return out

        _guarded_read_skill._repl_wrapped = True
        _guarded_read_skill.__name__ = getattr(orig_rs, "__name__", "read_skill")
        _guarded_read_skill.__doc__ = getattr(orig_rs, "__doc__", "")
        tools["read_skill"] = _guarded_read_skill


def _record_recent_work(workspace: str | Path, goal: str, actions: list[str], answer: str,
                        reason: str = "done", max_entries: int = 6) -> None:
    """Deterministically persist a compact cross-restart working-memory board (.mini_agent/recent_work.md).
    Skips trivial greetings and failed/stalled turns so self-poisoning loops never pollute memory."""
    goal_s = " ".join(str(goal or "").split())
    ans_s = " ".join(str(answer or "").split())
    if not goal_s:
        return
    if not actions and _trivial_greeting(goal_s):
        return
    # Never record failed/aborted/empty-search turns into working memory (prevents self-poisoning loops)
    if reason != "done":
        return
    if words.compiled("not_found").search(ans_s):
        return
    real_actions = [a for a in actions if not a.startswith(("todo_write(", "remember("))]
    found_paths = []
    for tok in _PATH_TOKEN_RE.findall(goal_s + " " + " ".join(real_actions) + " " + ans_s):
        clean = tok.rstrip(".,;:!?`'\"")
        if clean and clean not in found_paths:
            found_paths.append(clean)
        if len(found_paths) >= 6:
            break
    # Only persist turns that performed real tool work or referenced file paths
    # (keeps simple zero-tool Q&A isolated across independent sessions).
    if not real_actions and not found_paths:
        return
    from ..paths import home as _mini_home
    targets = [Path(workspace) / ".mini_agent" / "recent_work.md", _mini_home() / "recent_work.md"]
    written_resolved: set[Path] = set()
    stamp = time.strftime("%Y-%m-%d %H:%M")
    lines = [f"- [{stamp}] Goal: {goal_s[:160]}"]
    if real_actions:
        act_str = "; ".join(real_actions[:5])
        if len(real_actions) > 5:
            act_str += f" (+{len(real_actions) - 5})"
        lines.append(f"  Actions: {act_str[:260]}")
    if found_paths:
        lines.append(f"  Paths: {', '.join(found_paths)[:260]}")
    if ans_s:
        tag = "Result" if reason == "done" else f"Stopped({reason})"
        lines.append(f"  {tag}: {ans_s[:260]}")
    entry = "\n".join(lines)

    for path in targets:
        try:
            rp = path.resolve()
        except OSError:
            rp = path
        if rp in written_resolved:
            continue
        written_resolved.add(rp)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        existing: list[str] = []
        if path.is_file():
            try:
                raw = path.read_text(encoding="utf-8", errors="replace").strip()
                if raw:
                    existing = [blk.strip() for blk in re.split(r"\n(?=- \[)", raw) if blk.strip()]
            except OSError:
                existing = []
        existing.append(entry)
        kept = existing[-max_entries:]
        try:
            path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        except OSError:
            pass


def _make_cloud_brain(preferred: str = "") -> tuple[object | None, str]:
    """Build a cloud LLM instance from user's ~/.mini_agent/config.env for on-demand 1-step Brain Boost.
    Never touches external credential files; returns (None, reason) if no cloud API key is configured."""
    from ..llm.factory import create_llm, load_config
    cfg = dict(load_config())
    chosen = preferred.strip().lower()
    if not chosen:
        if cfg.get("DEEPSEEK_API_KEY"):
            chosen = "deepseek"
        elif cfg.get("OPENAI_API_KEY"):
            chosen = "openai"
        elif cfg.get("OPENROUTER_API_KEY"):
            chosen = "openrouter"
        elif cfg.get("QWEN_API_KEY") or cfg.get("DASHSCOPE_API_KEY"):
            chosen = "qwen"
        elif cfg.get("ANTHROPIC_API_KEY") or cfg.get("CLAUDE_API_KEY"):
            chosen = "claude"
    if not chosen:
        return None, "no cloud API key configured in ~/.mini_agent/config.env"
    cfg["LLM_BACKEND"] = chosen
    cfg.pop("LLM_MODEL", None)
    try:
        cloud_llm = create_llm(cfg)
    except Exception as e:
        return None, f"failed to init cloud brain ({chosen}): {e}"
    label = f"{provider_label(cloud_llm)}·{getattr(cloud_llm, 'model', '?')}"
    return cloud_llm, label


def _switch_model(agent, raw_target: str) -> tuple[bool, str]:
    """Hot-switch agent.llm (and agent.lifecycle.llm) in place without restarting."""
    from ..llm.factory import create_llm, load_config
    from ..llm.backends.ollama import OllamaLLM

    target = raw_target.strip()
    low = target.lower()
    cfg = dict(load_config())
    host = cfg.get("OLLAMA_HOST") or "http://localhost:11434"
    local_tags = _ollama_models(host)

    def _make_ollama(model_name: str):
        return OllamaLLM(model=model_name, host=host, stream=True, trust_env=False)

    try:
        new_llm = None
        if low in ("api", "deepseek", "api:deepseek"):
            cfg["LLM_BACKEND"] = "deepseek"
            cfg.pop("LLM_MODEL", None)
            new_llm = create_llm(cfg)
        elif low in ("local", "ollama"):
            chosen = cfg.get("OLLAMA_MODEL") or (local_tags[0] if local_tags else "qwen2.5:7b")
            new_llm = _make_ollama(chosen)
        elif low == "4b":
            chosen = next((t for t in local_tags if "4b" in t.lower()), "qwen3:4b-instruct-2507-q4_K_M")
            new_llm = _make_ollama(chosen)
        elif low == "7b":
            chosen = next((t for t in local_tags if "7b" in t.lower()), "qwen2.5:7b")
            new_llm = _make_ollama(chosen)
        elif low == "offline":
            new_llm = create_llm({"LLM_BACKEND": "offline"})
        elif low.startswith("ollama:"):
            chosen = target.split(":", 1)[1].strip()
            if not chosen:
                return False, "usage: /model ollama:<model-name>"
            new_llm = _make_ollama(chosen)
        elif low.startswith("api:"):
            rest = target.split(":", 1)[1].strip()
            if not rest:
                return False, "usage: /model api:<backend>[:<model>]"
            if ":" in rest:
                b, m = rest.split(":", 1)
                cfg["LLM_BACKEND"] = b.strip().lower()
                cfg["LLM_MODEL"] = m.strip()
                if cfg["LLM_BACKEND"] == "deepseek":
                    cfg["DEEPSEEK_MODEL"] = m.strip()
            else:
                cfg["LLM_BACKEND"] = rest.lower()
                cfg.pop("LLM_MODEL", None)
            new_llm = create_llm(cfg)
        elif target in local_tags:
            new_llm = _make_ollama(target)
        elif low.startswith("deepseek:") or low in ("deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"):
            chosen = target.split(":", 1)[1].strip() if ":" in target else target
            cfg["LLM_BACKEND"] = "deepseek"
            cfg["DEEPSEEK_MODEL"] = chosen
            cfg["LLM_MODEL"] = chosen
            new_llm = create_llm(cfg)
        elif ":" in target and target.split(":", 1)[0].strip().lower() in _KNOWN_BACKENDS:
            b, m = target.split(":", 1)
            b, m = b.strip().lower(), m.strip()
            if b == "ollama":
                new_llm = _make_ollama(m)
            else:
                cfg["LLM_BACKEND"] = b
                cfg["LLM_MODEL"] = m
                if b in ("claude", "anthropic"):
                    cfg["CLAUDE_MODEL"] = m
                elif b == "qwen":
                    cfg["QWEN_MODEL"] = m
                elif b == "deepseek":
                    cfg["DEEPSEEK_MODEL"] = m
                new_llm = create_llm(cfg)
        elif low in _KNOWN_BACKENDS:
            cfg["LLM_BACKEND"] = low
            cfg.pop("LLM_MODEL", None)
            new_llm = create_llm(cfg)
        else:
            avail = ", ".join([*_configured_api_options(cfg), *local_tags]) or "none"
            return False, f"unknown model {target!r} (available: {avail})"
    except Exception as e:
        return False, f"failed to switch model to {target!r}: {e}"

    agent.llm = new_llm
    if getattr(agent, "lifecycle", None) is not None:
        agent.lifecycle.llm = new_llm
    _configure_ollama_for_repl(agent)
    return True, f"switched to {provider_label(new_llm)}·{getattr(new_llm, 'model', '?')}"


def run_repl(resume: bool = False, agent_options: dict | None = None,
             session: str | Path | None = None, once: bool = False) -> int:
    """The plain terminal mode. resume (-c): continue the latest session of the agent's
    folder (with no terminal: its latest unfinished task, then exit with that task's
    status, like a one-shot task). Returns the exit status.
    session, once (a run of `--keep-alive`, whose supervisor holds the session's lock):
    continue the unfinished task of this session, then exit with its status."""
    console = Console()
    terminal = stdin_is_terminal()
    once = once or (resume and not terminal)       # continue one task, then exit: no prompt
    if once:
        stop_signals_raise()       # SIGTERM/SIGHUP stop the running tool too, like Ctrl+C
    stopped = {}           # the exit status of a run stopped by Ctrl+C or a signal
    live_now = []          # the Live display of the running turn, paused while asking

    def ask(action: str, args: dict) -> str:
        if not stdin_is_terminal():        # nobody to ask: the task stops (needs_approval)
            raise NeedsApproval(action)
        live = live_now[-1] if live_now else None
        if live is not None:
            live.stop()
        try:
            console.print(Text(f"Allow {action}?", style=f"bold {theme.ACCENT}"))
            console.print(Text(summarize_call(action, args), style=theme.TEXT))
            typed = console.input(Text("[y]es / [n]o / [a]lways for this tool / [b]ypass all: ",
                                       style=theme.SUBTLE))
        except (EOFError, KeyboardInterrupt):
            typed = "n"
        finally:
            if live is not None:
                live_now[-1] = _restarted(live)
        return ANSWERS.get(typed.strip().lower(), "no")

    options = dict(agent_options or {})
    approval_obj = None
    if options.get("approve") in ("ask", "auto"):
        approval_obj = Approval(options["approve"], ask=ask)
        options["approve"] = approval_obj
    elif options.get("approve") is None:
        approval_obj = Approval("auto", ask=ask)
        options["approve"] = approval_obj
    elif isinstance(options.get("approve"), Approval):
        approval_obj = options["approve"]
    _augment_repl_path()
    agent = Agent(use_memory=True, **options)
    _wrap_repl_bash(agent)
    _configure_ollama_for_repl(agent)
    folder = folder_of(agent)
    if session is not None:
        latest = Path(session)
    else:
        latest = latest_session(SESS_DIR, workspace=folder, unfinished=once) if resume else None
        if resume and latest is None and once:
            return 2                      # the command line says why (nothing_to_continue)
    path = latest or new_session_path(SESS_DIR)
    if session is None:
        busy = hold_session(path)         # one process per session
        if busy:
            print(busy, file=sys.stderr)
            return EXIT_BUSY
    log = SessionLog(path)
    pet = pets.choose_pet()
    plan_active = False

    if latest is not None:
        if terminal and not once:         # the history; continuing once, just the task
            _rebuild(console, log)
        for ev in log.events():
            if ev["type"] == "plan/mode":
                plan_active = ev["data"]["active"]
    else:
        # intro animation: rain reveal + wiggle cycles (Live plays frames, last frame finalizes)
        frames = list(pets.intro_frames(pet))
        with Live(frames[0][0], console=console, refresh_per_second=24,
                  transient=True) as live:
            for art, delay in frames:
                live.update(art)
                if delay:
                    time.sleep(delay)
        console.print(pets.render_pet(pet, 0))
        banner = Text(pets.PETS[pet]["banner"], style=theme.INACTIVE)
        banner.append("  — mini_agent (/model, /brain, /rsi, /bypass, /resume, /exit)", style=theme.SUBTLE)
        console.print(Text("NTU · Schmidt Sciences · @shichuan", style=theme.SUBTLE))
        console.print(banner)

    model = getattr(agent.llm, "model", "?")
    auto_brain = True
    last_turn_goal_box = [""]
    last_turn_facts_box: list[str] = []
    brain_note = ""
    if type(agent.llm).__name__ == "OllamaLLM":
        from ..llm.factory import load_config as _lc_banner
        if any(_lc_banner().get(k) for k in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "QWEN_API_KEY", "ANTHROPIC_API_KEY")):
            brain_note = "  |  /auto-brain on (borrow cloud 1 step on stall; /brain anytime)"
    console.print(Text(f"{provider_label(agent.llm)}·{model}{brain_note}", style=theme.SUBTLE))
    if latest is None and terminal and not once:
        from .common import _sessions, same_folder
        has_prev = any(p != path and fld is not None and same_folder(fld, folder) for p, fld in _sessions(SESS_DIR))
        if has_prev:
            console.print(Text("tip: run /resume (or `mini_agent -c`) to continue your previous session", style=theme.INACTIVE))

    def conversation_text(limit=1600, until_seq=None):
        msgs = log.derive_messages(until_seq=until_seq)
        lines = []
        for m in msgs:
            if m["role"] == "user":
                lines.append("User: " + str(m["content"]))
            elif m["role"] == "assistant":
                lines.append("Assistant: " + str(m["content"]))
        return "\n".join(lines)[-limit:]

    def run_turn(goal, conversation, state=None) -> str:
        """Run (or continue, with state) one turn, showing it live and logging every event.
        Returns how it ended: the turn/end reason, or "interrupted" / "error"."""
        status = LiveStatus()
        calls = {}
        turn_actions = []
        ended = {"reason": "error"}
        with Live(status, console=console, refresh_per_second=12,
                  transient=True) as live:
            live_now.append(live)

            def on_event(t, /, **d):
                log.append(t, **d)
                if t == "turn/end":
                    ended["reason"] = d.get("reason")
                    ans_text = str(d.get("answer") or "")
                    if d.get("reason") == "done" and ans_text.strip():
                        ans = ans_text
                        if turn_actions:
                            act_line = "; ".join(turn_actions[:8])
                            if len(turn_actions) > 8:
                                act_line += f" (+{len(turn_actions) - 8} more)"
                            ans = f"[Actions: {act_line}]\n{ans}"
                        log.append("assistant/message", content=ans)
                    if type(agent.llm).__name__ != "OfflineLLM":
                        _record_recent_work(folder, goal, turn_actions, ans_text, reason=str(d.get("reason") or "done"))
                if t == "step/start":
                    status.mode = "think"
                    status.verb = theme.pick_verb()
                    status.started = time.time()
                    status.reasoning = ""
                    status.text = ""
                elif t == "assistant/chunk":
                    if d.get("kind") == "reasoning":
                        status.reasoning += d["text"]
                    else:
                        status.text += d["text"]
                elif t == "step/think" and not failed_call(d):
                    _print_think(live.console, d)
                elif t == "tool/call":
                    calls[d["call_id"]] = d
                    status.mode = "tool"
                    status.tool_line = f"{d['name']}({d['args']})"
                    try:
                        summary = summarize_call(d["name"], d.get("args") or {}).splitlines()[0][:100]
                    except Exception:
                        summary = str(d.get("args", ""))[:80]
                    turn_actions.append(f"{d['name']}({summary})")
                elif t == "tool/result":
                    _print_tool(live.console, calls.pop(d["call_id"], {}), d)
                    status.mode = "think"
                elif t == "todo/write":
                    _print_todos(live.console, d["todos"])
                elif t == "context/compact":
                    live.console.print(Text(compact_notice(d), style=theme.INACTIVE))
                elif t == "brain/boost":
                    live.console.print(Text(
                        f"⚡ Brain Boost ({d.get('used')}/{d.get('limit')}): borrowing {d.get('provider')} "
                        f"for 1 step ({d.get('reason', 'unstick')})",
                        style=f"bold {theme.WARNING}",
                    ))
                elif t == "rsi/learn":
                    live.console.print(Text(
                        f"⚙ RSI learned [{d.get('error_class')}] ({d.get('kind')}, hits={d.get('hits')}): {d.get('rule')}",
                        style=f"bold {theme.SPIN}",
                    ))
                elif t == "turn/end":
                    if shows_answer(d):
                        live.console.print(Text("● Answer:", style=f"bold {theme.ACCENT}"))
                        live.console.print(Markdown(str(d["answer"])))
                    if stop_notice(d):
                        live.console.print(Text(stop_notice(d), style=theme.WARNING))

            try:
                enable_resilience = (not once) or (type(agent.llm).__name__ == "OllamaLLM")
                if state is None:
                    turn_state = State(goal=goal)
                    turn_state.preloaded = True
                    turn_state.dedup_repeats = enable_resilience
                else:
                    turn_state = state
                    turn_state.dedup_repeats = enable_resilience
                if auto_brain and type(agent.llm).__name__ == "OllamaLLM":
                    turn_state.brain_boost = _make_cloud_brain
                    turn_state.brain_boost_max = 2
                else:
                    turn_state.brain_boost = None
                agent.run(goal, on_event=on_event, conversation=conversation, state=turn_state)
                last_turn_goal_box[0] = goal
                facts_now = list(getattr(turn_state, "blackboard_facts", []) or [])
                if facts_now:
                    last_turn_facts_box[:] = facts_now
            except KeyboardInterrupt as e:
                ended["reason"] = "interrupted"
                stopped["status"] = interrupted_status(e)
                if once:
                    live.console.print(Text(interrupted_line(e), style=theme.WARNING))
                else:
                    live.console.print(Text("Interrupted. Type the next message, or later run "
                                            "`mini_agent -c` to continue this task.", style=theme.WARNING))
            except Exception as e:
                ended["reason"] = "error"
                live.console.print(Text(f"[internal error] {e}", style=theme.ERROR))
            finally:
                shown = live_now.pop()
                if shown is not live:          # the one started after an approval prompt
                    shown.stop()
        return ended["reason"]

    if latest is not None:
        unfinished = log.unfinished_turn()
        if unfinished is not None:
            # -c: continue the task that did not finish, from its last completed step
            state = resume_state(unfinished)
            note_approval_now(state, unfinished, options.get("approve"), terminal)
            if state is None:                 # sent, but the program stopped before it began
                note = f"Running the task sent before the program stopped: {unfinished['goal']}"
            else:
                kept = len(state.steps)
                note = (f"Continuing the unfinished task ({unfinished['reason']}, "
                        f"{kept} step{'' if kept == 1 else 's'} kept): {unfinished['goal']}")
            console.print(Text(note, style=theme.INACTIVE))
            conversation = session_conversation(agent, log, conversation_text,
                                                until_seq=unfinished["before_seq"])
            if plan_active:
                conversation = PLAN_GUIDANCE + conversation
            if state is None:                 # its message is logged; record it in user.md once
                mark_message(agent, log, unfinished.get("message_seq"))
            reason = run_turn(unfinished["goal"], conversation, state=state)
            if once:                          # like a one-shot task: no prompt, its status
                return stopped.get("status") or exit_status(reason)
    if once:
        # nothing unfinished: the command line said so (2); a --keep-alive run has nothing left (0)
        return 0 if session is not None else 2

    last_turn_reason = ""
    while True:
        try:
            prompt_t = Text()
            if approval_obj is not None and approval_obj.policy == "auto":
                prompt_t.append("bypass ", style=f"bold {theme.WARNING}")
            prompt_t.append("❯ ", style=f"bold {theme.ACCENT}")
            goal = console.input(prompt_t)
        except (EOFError, KeyboardInterrupt):
            break
        goal = goal.strip()
        if not goal:
            continue
        if goal in ("/exit", "/quit"):
            break
        if goal == "/clear-recent":
            rw = Path(folder) / ".mini_agent" / "recent_work.md"
            try:
                if rw.exists():
                    rw.unlink()
                console.print(Text("✻ cleared workspace recent_work.md", style=theme.INACTIVE))
            except OSError as e:
                console.print(Text(f"✻ failed to clear recent_work.md: {e}", style=theme.ERROR))
            continue
        if goal == "/resume":
            prev = latest_session(SESS_DIR, workspace=folder)
            if prev is None or prev == path:
                # look for the most recent earlier session in this folder (excluding current)
                from .common import _sessions, same_folder
                prev = next((p for p, fld in _sessions(SESS_DIR)
                             if p != path and fld is not None and same_folder(fld, folder)), None)
            if prev is None:
                console.print(Text("✻ no earlier session to resume in this folder", style=theme.WARNING))
                continue
            busy = hold_session(prev)
            if busy:
                console.print(Text(f"✻ {busy}", style=theme.ERROR))
                continue
            path = prev
            log = SessionLog(path)
            console.print(Text(f"✻ resumed session {path.name}", style=theme.SUCCESS))
            _rebuild(console, log)
            continue
        if goal == "/rsi" or goal.startswith("/rsi "):
            from ..core.agent.rsi import clear_learned_rules, learned_rules_path, load_learned_rules
            mem_dir = agent.memory.long_term_file.parent if getattr(agent, "memory", None) is not None else None
            arg = goal[4:].strip().lower() if goal.startswith("/rsi ") else ""
            if arg in ("clear", "reset"):
                removed = clear_learned_rules(mem_dir)
                console.print(Text(
                    "✻ cleared learned RSI rules" if removed else "✻ no learned RSI rules to clear",
                    style=theme.SUCCESS if removed else theme.INACTIVE,
                ))
            else:
                rules = load_learned_rules(mem_dir)
                p = learned_rules_path(mem_dir)
                if rules:
                    console.print(Text(f"⚙ Learned RSI guardrails ({p}):\n{rules}", style=theme.INACTIVE))
                else:
                    console.print(Text(f"✻ no learned RSI rules yet ({p}); rules auto-distill when errors occur", style=theme.INACTIVE))
            continue
        if goal == "/auto-brain" or goal.startswith("/auto-brain "):
            arg = goal[11:].strip().lower() if goal.startswith("/auto-brain ") else ""
            if arg in ("on", "true", "1"):
                auto_brain = True
            elif arg in ("off", "false", "0"):
                auto_brain = False
            elif not arg:
                auto_brain = not auto_brain
            else:
                console.print(Text("✻ usage: /auto-brain [on|off]  (no arg toggles)", style=theme.INACTIVE))
                continue
            state_txt = "on (borrows cloud brain 1 step on stall, max 2/turn)" if auto_brain else "off (stays 100% local)"
            console.print(Text(f"✻ auto-brain {state_txt}", style=theme.SUCCESS if auto_brain else theme.INACTIVE))
            continue
        if goal in ("/brain", "/boost") or goal.startswith(("/brain ", "/boost ")):
            raw_arg = goal.split(None, 1)[1].strip() if " " in goal else ""
            cloud_llm, cloud_label = _make_cloud_brain()
            if cloud_llm is None:
                console.print(Text(f"✻ /brain unavailable: {cloud_label}", style=theme.ERROR))
                continue
            if raw_arg:
                brain_goal = (
                    f"{raw_arg}\n"
                    "[Brain Boost mode: focused cloud reasoning step (max 6 steps). "
                    "Be decisive, ground in verified evidence, and finish cleanly so control returns to the local model.]"
                )
            else:
                facts_blk = "\n".join(f"- {x}" for x in last_turn_facts_box[-5:])
                if last_turn_goal_box[0] or facts_blk:
                    brain_goal = (
                        f"Deeply review and improve the answer for the previous request: {last_turn_goal_box[0] or '(see conversation)'}.\n"
                        + (f"Verified facts already gathered locally:\n{facts_blk}\n" if facts_blk else "")
                        + "[Brain Boost mode: synthesize directly from the verified facts above (run at most 1–2 quick targeted checks "
                        "only if essential; do NOT do exhaustive file copying or multi-script crawls). "
                        "Give concise, high-leverage, evidence-backed analysis and concrete next steps, then reply with action='done'.]"
                    )
                else:
                    console.print(Text("✻ usage: /brain <question or task>  (or run /brain right after a local turn to deepen it)", style=theme.INACTIVE))
                    continue
            prev_llm = agent.llm
            prev_lc_llm = getattr(agent.lifecycle, "llm", None) if getattr(agent, "lifecycle", None) is not None else None
            prev_max_steps = getattr(agent.config, "max_steps", 100)
            prev_max_tokens = getattr(agent.config, "max_tokens", 1_000_000)
            prev_label = f"{provider_label(prev_llm)}·{getattr(prev_llm, 'model', '?')}"
            console.print(Text(f"⚡ Borrowing {cloud_label} for a focused Brain Boost (max 6 steps; will auto-return to {prev_label})...", style=f"bold {theme.WARNING}"))
            agent.llm = cloud_llm
            agent.config.max_steps = min(int(prev_max_steps), 6)
            agent.config.max_tokens = min(int(prev_max_tokens), 120_000)
            if getattr(agent, "lifecycle", None) is not None:
                agent.lifecycle.llm = cloud_llm
            try:
                conversation = session_conversation(agent, log, conversation_text)
                if plan_active:
                    conversation = PLAN_GUIDANCE + conversation
                mark_message(agent, log, log.append("user/message", content=f"[/brain] {raw_arg or 'deepen previous answer'}", workspace=folder)["seq"])
                last_turn_reason = run_turn(brain_goal, conversation)
            finally:
                agent.llm = prev_llm
                agent.config.max_steps = prev_max_steps
                agent.config.max_tokens = prev_max_tokens
                if getattr(agent, "lifecycle", None) is not None and prev_lc_llm is not None:
                    agent.lifecycle.llm = prev_lc_llm
                console.print(Text(f"⚡ Brain Boost done — back on {prev_label}", style=theme.INACTIVE))
            continue
        if goal == "/models" or goal == "/model" or goal.startswith("/model "):
            arg = goal[6:].strip() if goal.startswith("/model ") else ""
            if not arg or goal == "/models":
                console.print(Text(_format_models_status(agent), style=theme.INACTIVE))
            else:
                ok, msg = _switch_model(agent, arg)
                console.print(Text(f"✻ {msg}", style=theme.SUCCESS if ok else theme.ERROR))
            continue
        if goal == "/bypass" or goal.startswith("/bypass ") or goal in ("/auto", "/ask"):
            if approval_obj is None:
                console.print(Text("✻ bypass toggle is unavailable with a custom approval hook",
                                   style=theme.WARNING))
                continue
            if goal == "/auto":
                want_bypass = True
            elif goal == "/ask":
                want_bypass = False
            else:
                arg = goal[7:].strip().lower()
                if arg in ("on", "true", "1", "auto"):
                    want_bypass = True
                elif arg in ("off", "false", "0", "ask"):
                    want_bypass = False
                elif not arg:
                    want_bypass = (approval_obj.policy != "auto")
                else:
                    console.print(Text("✻ usage: /bypass [on|off]  (no arg toggles)", style=theme.INACTIVE))
                    continue
            if want_bypass:
                approval_obj.policy = "auto"
                console.print(Text("✻ bypass mode on (running all tools without asking; /bypass off to ask again)",
                                   style=theme.WARNING))
            else:
                approval_obj.policy = "ask"
                approval_obj.always.clear()
                console.print(Text("✻ bypass mode off (asking before risky tools)",
                                   style=theme.INACTIVE))
            continue
        if goal.startswith("/plan"):
            arg = goal[5:].strip()
            plan_active = arg != "off"
            log.append("plan/mode", active=plan_active)
            console.print(Text(f"✻ plan mode {'on' if plan_active else 'off'}",
                               style=theme.INACTIVE))
            if not plan_active or not arg:
                continue
            goal = arg

        if last_turn_reason == "interrupted" and getattr(agent, "lifecycle", None) is not None:
            # User interrupted previous turn and typed a brand-new message in the same REPL:
            # close the interrupted handoff so weak models do not get hijacked by the abandoned goal.
            try:
                from ..lifecycle import notes as _ln
                hpath = _ln.inside(Path(folder)) / "handoff.md"
                if hpath.is_file() and _ln.open_handoff(hpath):
                    _ln.close_handoff(hpath, f"closed · superseded by new interactive message at {_ln.now()}")
            except Exception:
                pass
        conversation = session_conversation(agent, log, conversation_text)
        if plan_active:
            conversation = PLAN_GUIDANCE + conversation
        mark_message(agent, log, log.append("user/message", content=goal, workspace=folder)["seq"])
        last_turn_reason = run_turn(goal, conversation)
    return 0


def main(resume: bool = False, agent_options: dict | None = None) -> int:
    return run_repl(resume=resume, agent_options=agent_options)


if __name__ == "__main__":
    main()
