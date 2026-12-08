"""Parallel Action Critic + Direct RSI (Runtime Self-Improvement) for local-first Harness.

Runs deterministically in <1 ms alongside every tool step (zero extra LLM calls):
1. Pre-action critic: intercepts obvious indirect futile actions BEFORE execution
   (e.g., using `write_file` to write clarifying questions addressed to the user, or
   re-attempting a write path outside the workspace that already failed in this turn).
2. Post-action critic: classifies both DIRECT errors (`outside_workspace_write`,
   `missing_tool_arg`, `command_not_found`, `unknown_tool`) and INDIRECT futile outcomes
   (`write_question_to_file`, `redundant_meta_action`, `empty_query_output`,
   `premature_punt_on_build`).
3. Direct RSI distillation: immediately pins the crisp 1-line English guardrail into
   the turn's Working Blackboard (so the very next step obeys it) AND persists it
   atomically to `<memory_dir>/learned_rules.md` (deduped by rule key, capped to 8 rules
   and <= 900 chars) so future turns/sessions stop repeating the same mistake.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

MAX_LEARNED_RULES = 8
MAX_LEARNED_CHARS = 900

_USER_PROMPT_IN_FILE_RE = re.compile(
    r"(?:please\s+provide|could\s+you\s+provide|need\s+more\s+details|target\s+audience|"
    r"purpose\s+and\s+content\s+of|请提供|需要了解更多|目标受众|具体部分或幻灯片|需要涵盖的关键点)",
    re.I,
)
_SCRATCH_INFO_PATH_RE = re.compile(
    r"(?:^/tmp/|info\.txt$|questions?\.txt$|prompt\.txt$|details\.txt$|clarif)",
    re.I,
)
_BUILD_GOAL_RE = re.compile(
    r"(?:直接换|做新的|重做|重写|重新设计|改一下|生成.*ppt|制作.*ppt|新建.*ppt|"
    r"\b(?:create|make|build|replace|redesign|generate|rewrite)\b.*(?:ppt|pptx|slide|deck|script|file))",
    re.I,
)
_PUNT_ANSWER_RE = re.compile(
    r"(?:请提供.*(?:目的|受众|关键点|详细|信息)|需要.*提供.*(?:信息|详情)|您已经有关于.*详细信息|"
    r"please\s+provide\s+(?:more\s+)?details|to\s+proceed[, ]+.*provide|need\s+more\s+information\s+about)",
    re.I,
)

# Canonical pure-English RSI guardrails (kept short so 8K local contexts never bloat)
RSI_RULES: dict[str, str] = {
    "write_question_to_file": (
        "Never use `write_file` to write questions for the user; reply directly with "
        "`action='done'` and put your question in `args.answer`."
    ),
    "outside_workspace_write": (
        "File tools (`write_file`/`edit_file`) only work inside the current workspace; "
        "always use relative paths like `out/<filename>` and NEVER write outside the workspace."
    ),
    "redundant_meta_action": (
        "Do NOT repeat `todo_write` or `remember` without real progress; to ask the user "
        "or finish, use `action='done'` directly."
    ),
    "missing_tool_arg": (
        "Check exact tool parameter names before calling (e.g. `read_skill(name=...)`, "
        "`inspect_pptx(path=...)`, `bash(cmd=...)`, `write_file(path=..., content=...)`)."
    ),
    "command_not_found": (
        "When a CLI command is missing, switch to Python (`run_python` or `python3 -c`) "
        "or an installed helper in `~/bin` instead of retrying the missing command."
    ),
    "empty_query_output": (
        "When a search/grep returns 0 matches or no output, change strategy (`ls -la` / "
        "`find` with broader pattern or check `[Memory]` paths) instead of repeating the same filter."
    ),
    "premature_punt_on_build": (
        "When the user says to replace/redo an existing file or deck already in context, "
        "actually build a concrete draft inside `out/` using `write_file`/`run_python`/`bash` "
        "instead of repeatedly asking the user for generic details."
    ),
}


@dataclass
class CriticFinding:
    kind: str            # "direct_error" | "indirect_futile"
    error_class: str     # key in RSI_RULES (or generic class)
    rule: str            # concise English guardrail for Blackboard + learned_rules.md
    feedback: str = ""   # optional pre-action block message (non-empty => intercept before execute)
    mask_action: str = ""  # optional tool name to temporarily mask on the next step
    force_boost: bool = False  # True if this indirect futility should immediately invoke 1-step Brain Boost


def analyze_pre_action(
    action: str,
    args: dict,
    *,
    seen_error_classes: dict[str, int],
    workspace: str = "",
) -> Optional[CriticFinding]:
    """Parallel pre-execution critic: catches indirect futile actions and repeated direct-error classes."""
    if not isinstance(args, dict):
        args = {}

    # 1. Indirect futile action: trying to talk to the user via write_file(...)
    if action == "write_file":
        path_s = str(args.get("path") or "").strip()
        content_s = str(args.get("content") or "").strip()
        if (
            content_s
            and len(content_s) < 600
            and _USER_PROMPT_IN_FILE_RE.search(content_s)
            and (_SCRATCH_INFO_PATH_RE.search(path_s) or not path_s.endswith((".py", ".js", ".md", ".json", ".pptx", ".html", ".sh")))
        ):
            rule = RSI_RULES["write_question_to_file"]
            return CriticFinding(
                kind="indirect_futile",
                error_class="write_question_to_file",
                rule=rule,
                feedback=(
                    f"Notice (Action Critic — Indirect Futility): You tried to write a question for the user "
                    f"into `{path_s or 'a file'}`. Files cannot communicate with the user! "
                    "If you truly need clarification, reply directly with `action='done'` and put your question "
                    "in `args.answer`. If you already have enough context to build the file, write the actual "
                    "deliverable/script inside the workspace (e.g. `out/...`)."
                ),
                mask_action="write_file",
            )

        # 2. Direct error repeat: already failed outside_workspace_write earlier in this turn
        if (
            seen_error_classes.get("outside_workspace_write", 0) >= 1
            and (path_s.startswith("/tmp/") or path_s.startswith("/Users/") or (workspace and path_s.startswith("/") and not path_s.startswith(workspace)))
        ):
            rule = RSI_RULES["outside_workspace_write"]
            return CriticFinding(
                kind="direct_error",
                error_class="outside_workspace_write",
                rule=rule,
                feedback=(
                    f"Error (Action Critic — Repeated Outside-Workspace Write): `{path_s}` is outside the workspace "
                    f"({workspace or 'current workspace'}). Do NOT target `/tmp/` or `/Users/`. "
                    "Use a relative path inside the workspace such as `out/<filename>`."
                ),
                mask_action="",
            )

    return None


def analyze_post_action(
    action: str,
    args: dict,
    result: str,
) -> Optional[CriticFinding]:
    """Parallel post-execution critic: classifies direct tool errors & indirect futile outputs."""
    res = str(result or "").strip()
    if not res:
        return None
    low = res.lower()

    # Direct errors
    if "outside the workspace" in low:
        return CriticFinding(
            kind="direct_error",
            error_class="outside_workspace_write",
            rule=RSI_RULES["outside_workspace_write"],
        )
    if "missing required argument" in low or "unexpected keyword argument" in low:
        return CriticFinding(
            kind="direct_error",
            error_class="missing_tool_arg",
            rule=RSI_RULES["missing_tool_arg"],
        )
    if "command not found" in low:
        return CriticFinding(
            kind="direct_error",
            error_class="command_not_found",
            rule=RSI_RULES["command_not_found"],
        )

    # Indirect futile outputs (no exception, yet zero progress)
    if res.startswith(("(0 matches", "(no output")):
        return CriticFinding(
            kind="indirect_futile",
            error_class="empty_query_output",
            rule=RSI_RULES["empty_query_output"],
        )
    if res.startswith("Notice:") and action in ("todo_write", "remember"):
        return CriticFinding(
            kind="indirect_futile",
            error_class="redundant_meta_action",
            rule=RSI_RULES["redundant_meta_action"],
            mask_action=action,
        )
    return None


def is_premature_build_punt(
    goal: str,
    answer: str,
    *,
    has_context: bool,
    ran_build_tool: bool,
) -> bool:
    """Detect when user explicitly asked to replace/build/redo an existing target in context
    (e.g. '就是那个ppt 你觉得哪里不好 直接换' / '做新的'), yet weak local model punts with '请提供...'
    without running any creation tool."""
    if ran_build_tool or not has_context:
        return False
    g = str(goal or "").strip()
    a = str(answer or "").strip()
    if not g or not a:
        return False
    return bool(_BUILD_GOAL_RE.search(g) and _PUNT_ANSWER_RE.search(a))


def learned_rules_path(memory_dir: Optional[Path] = None) -> Path:
    """Return path to persistent learned_rules.md inside memory dir (or ~/.mini_agent/memory)."""
    if memory_dir is not None:
        return Path(memory_dir) / "learned_rules.md"
    from ...paths import home as _mini_home
    return _mini_home() / "memory" / "learned_rules.md"


def record_learned_rule(
    error_class: str,
    rule: str,
    *,
    memory_dir: Optional[Path] = None,
    max_rules: int = MAX_LEARNED_RULES,
) -> tuple[bool, int]:
    """Atomically upsert a distilled RSI guardrail into learned_rules.md.

    Format per line:
      - [error_class | hits=N | YYYY-MM-DD HH:MM] <concise English rule>
    Returns (is_new_or_updated, hit_count).
    """
    key = re.sub(r"[^a-zA-Z0-9_-]", "", str(error_class or "")).strip()
    rule_s = " ".join(str(rule or "").split())
    if not key or not rule_s:
        return False, 0
    path = learned_rules_path(memory_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False, 0

    existing: list[tuple[str, int, str, str]] = []  # (key, hits, stamp, rule_text)
    line_re = re.compile(r"^- \[([a-zA-Z0-9_-]+)\s*\|\s*hits=(\d+)\s*\|\s*([^\]]+)\]\s*(.+)$")
    if path.is_file():
        try:
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = line_re.match(ln.strip())
                if m:
                    existing.append((m.group(1), int(m.group(2)), m.group(3).strip(), m.group(4).strip()))
        except OSError:
            existing = []

    stamp = time.strftime("%Y-%m-%d %H:%M")
    updated = False
    new_hits = 1
    out_items: list[tuple[str, int, str, str]] = []
    for k, hits, ts, rtxt in existing:
        if k == key:
            new_hits = hits + 1
            updated = True
            continue
        out_items.append((k, hits, ts, rtxt))
    out_items.append((key, new_hits, stamp, rule_s))
    # Keep most recently triggered / highest-hit rules within strict cap
    out_items = out_items[-max_rules:]

    rendered = "\n".join(f"- [{k} | hits={h} | {ts}] {r}" for k, h, ts, r in out_items) + "\n"
    try:
        tmp = path.with_suffix(".md.tmp")
        tmp.write_text(rendered, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        return False, new_hits
    return (not updated) or (new_hits <= 3), new_hits


def load_learned_rules(memory_dir: Optional[Path] = None, max_chars: int = MAX_LEARNED_CHARS) -> str:
    """Read learned_rules.md for prompt injection (strictly capped for 8K local contexts)."""
    path = learned_rules_path(memory_dir)
    if not path.is_file():
        return ""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not raw:
        return ""
    # Strip hit/timestamp metadata when injecting into prompt to keep token count minimal
    clean_lines = []
    line_re = re.compile(r"^- \[([a-zA-Z0-9_-]+)\s*\|\s*hits=\d+\s*\|\s*[^\]]+\]\s*(.+)$")
    for ln in raw.splitlines():
        m = line_re.match(ln.strip())
        if m:
            clean_lines.append(f"- [{m.group(1)}] {m.group(2).strip()}")
        elif ln.strip():
            clean_lines.append(ln.strip())
    txt = "\n".join(clean_lines)
    if len(txt) > max_chars:
        txt = txt[-max_chars:]
    return txt


def clear_learned_rules(memory_dir: Optional[Path] = None) -> bool:
    """Remove learned_rules.md (used by `/rsi clear`)."""
    path = learned_rules_path(memory_dir)
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        return False
    return False
