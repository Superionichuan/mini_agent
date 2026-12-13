"""The agent loop, event-emitting version

Every node in the loop emits an event via on_event(type, **data) instead of
printing directly. The default (no on_event, verbose=True) uses the built-in
console renderer whose output matches the plain version exactly (fully
backward compatible).

Event protocol (same taxonomy as mini_agent.session):
    turn/start   {goal, name}
    step/start   {step}
    step/think   {step, thought, action, args, tokens_in, tokens_out}
                 (and markup: true when the action was read from the model's own tool-call
                 markup; the screen then shows a note instead of the markup)
    tool/call    {step, call_id, name, args}
    tool/result  {step, call_id, content, is_error}
    todo/write   {todos}                       (after a successful todo_write)
    turn/end     {answer, reason}   reason in: done | token_limit | max_steps | invalid_reply |
                                    llm_error (the model call failed: bad key, network, ...) |
                                    no_recording (offline mode: no recorded reply matches) |
                                    context_full (lifecycle: even compacted, the prompt would
                                    not fit the model's window) |
                                    needs_approval (a risky call needs a yes and there is no
                                    terminal to ask; also carries tool)
    context/compact {step, before_tokens, after_tokens, method, at, replaced, steps}
                                    (with a lifecycle: the steps were slimmed before this call)

One event stream, many consumers:
    - console renderer (default, plain output)
    - rich/textual UI (top-tier interface)
    - SessionLog (persist -> projection / fork / replay)
"""
from ..state import State, add_step, format_history
from ..executor import execute
from ..prompt import build_prompt, load_prompt
from ...tools.spec import ToolSet
from ..policy import NeedsApproval, resolve_approval
from .think import think
from .check_done import is_done


def failed_call(d: dict) -> bool:
    """True for the step/think event of a model call that failed (no reply; the turn/end
    that follows says why): renderers skip it."""
    return d.get("action") is None and bool((d.get("args") or {}).get("llm_error"))


def console_renderer(type: str, /, **d):
    """Default renderer: reproduces the plain print output."""
    if type == "context/compact":
        print(f"\n  [context compacted before step {d.get('step')}: {d.get('before_tokens', 0):,} -> "
              f"{d.get('after_tokens', 0):,} tokens, {d.get('method', '?')}]")
    elif type == "step/think" and not failed_call(d):
        total = d["tokens_in"] + d["tokens_out"]
        print(f"\n[{d['name']} Step {d['step']}]")
        print(f"  Tokens: {d['tokens_in']:,} in + {d['tokens_out']:,} out = {total:,} total")
        print(f"  Think: {d['thought'][:100]}")
        print(f"  Action: {d['action']}({d['args']})")
    elif type == "tool/result":
        content = d["content"]
        display = content[:500] + "..." if len(content) > 500 else content
        print(f"  Result: {display}")
    elif type == "turn/end":
        if d["reason"] == "done":
            print("  -> done")
        elif d["reason"] == "token_limit":
            print(f"  -> token limit ({d.get('detail', '')})")
        else:
            print(f"  -> stopped: {d['answer']}")


def run_agent(
    llm,
    tools,
    tool_desc,
    goal: str,
    max_steps: int = 100,
    max_tokens: int = 130000,
    name: str = "agent",
    verbose: bool = True,
    skills_prompt: str = "",
    memory_prompt: str = "",
    on_event=None,
    conversation: str = "",
    prompt_name: str = "agent",
    approve=None,
    lifecycle=None,
    state: State = None,
) -> str:
    """Run the agent main loop.

    tools: a list of functions / ToolSpecs, or a dict of name -> function.
    tool_desc: the [Tools] text; None = rendered from the tools.
    on_event(type, **data): event callback. None = default console rendering.
    conversation: prior dialogue of this session (projected from the session log).
    approve: None (allow all), a policy "ask" | "auto" | "deny", an Approval, or a
             function approve(action, args) -> bool checked before each tool call.
    lifecycle: None, or a mini_agent.lifecycle.Lifecycle: written memory, compaction before
             each model call, a handoff at every stop (the lines marked "lifecycle").
    state: an unfinished turn to continue (mini_agent.lifecycle.restore_steps); None = new.
    """
    toolset = ToolSet.build(tools, tool_desc)
    funcs, tool_desc = toolset.funcs, toolset.desc
    approve = resolve_approval(approve, [n for n, s in toolset.specs.items() if s.risky])
    if on_event is None:
        emit = console_renderer if verbose else (lambda type, **d: None)
    else:
        emit = on_event

    resumed = state is not None and not getattr(state, "preloaded", False)
    if state is None:
        state = State(goal=goal)

    # Reset LLM token counters
    if hasattr(llm, 'reset_usage'):
        llm.reset_usage()
    elif hasattr(llm, 'total_prompt_tokens'):
        llm.total_prompt_tokens = 0
        llm.total_completion_tokens = 0

    if lifecycle is not None:  # lifecycle: follow this turn (turn/end writes the handoff)
        emit = lifecycle.attach(emit, state, resumed=resumed)
        memory_prompt = lifecycle.start(goal, memory_prompt)

    def history_of():
        if lifecycle is None:
            history = format_history(state)
        else:  # lifecycle: it keeps the prompt under the window; no step is dropped silently
            history = format_history(state, max_tokens=lifecycle.history_tokens)
        if conversation:
            history = f"[Earlier in this session]\n{conversation}\n[This turn]\n" + history
        return history

    def prompt_of(memory):  # the prompt think() sends with this memory (lifecycle measures it)
        return build_prompt(goal, tool_desc, history_of(), skills=skills_prompt, memory=memory,
                            template=load_prompt(prompt_name))

    try:
        emit("turn/start", goal=goal, name=name, **({"resumed": True} if resumed else {}))

        invalid = 0  # consecutive replies that did not parse
        repeat_streak = 0  # consecutive duplicate/todo_write retries when dedup_repeats is enabled
        todo_cooldown = False  # True after todo_write until a real non-meta tool succeeds
        todo_locked = False    # Once todo_write is blocked in this turn, keep it masked for the rest of the turn
        remember_cooldown = False  # True after remember until a real non-meta tool succeeds
        remember_locked = False    # Once remember is blocked in this turn, keep it masked for the rest of the turn
        last_todo_payload = None
        seen_readonly: dict[str, str] = {}  # canonical (action, args) -> real output across 3-cycles in this turn
        seen_failed_calls: dict[str, str] = {}  # canonical (action, args) -> error output (cleared after write_file)
        bb_facts: list[str] = []     # Working Blackboard: pinned verified facts across compactions
        bb_failed: list[str] = []    # Working Blackboard: tried-and-failed calls to avoid repeating
        rsi_guardrails: list[str] = []  # Direct RSI: distilled guardrails pinned for the rest of this turn
        error_class_counts: dict[str, int] = {}  # tracks direct/indirect failures by error class (not just exact args)
        temp_mask_next: set[str] = set()  # one-step schema mask from Parallel Action Critic
        ran_build_tool = False       # True once a real creation/modification tool succeeds
        build_punt_bounced = False   # Bounce at most once if model punts with '请提供...' on an explicit build/replace goal
        critique_used = False        # Quality Gate: bounce at most once per turn if review answer is too generic
        critique_rewrite_next = False  # Phase Tool Gating: on the Quality Gate rewrite step, lock action to ['done']
        analysis_phase = False       # Phase Tool Gating: once target material is collected, hide meta noise tools
        boosts_used = 0              # On-demand cloud Brain Boost count used in this turn
        boost_next_step = False      # When True, borrow cloud brain for the next single think() step only
        boost_reason = ""

        import re as _re
        from .rsi import (
            RSI_RULES as _RSI_RULES,
            analyze_post_action as _analyze_post_action,
            analyze_pre_action as _analyze_pre_action,
            is_premature_build_punt as _is_premature_build_punt,
            record_learned_rule as _record_learned_rule,
        )
        _ws_m = _re.search(r"^Workspace:\s*(.+)$", str(tool_desc or ""), _re.M)
        _ws_str = _ws_m.group(1).strip() if _ws_m else ""
        _REVIEW_GOAL_RE = _re.compile(
            r"检查|建议|审查|分析|对比|评价|修改|优化|诊断|复核|review|audit|suggest|feedback|critique",
            _re.I,
        )
        _EVIDENCE_RE = _re.compile(
            r"Slide\s*\d+|第\s*\d+\s*页|B[1-9]\b|占位|邮箱|示意|跳号|\.pptx|\.pdf|\.py|\.md|line\s*\d+|/Users/|/home/",
            _re.I,
        )

        def _apply_rsi(finding, cur_step: int) -> int:
            """Pin distilled guardrail into Blackboard, persist to learned_rules.md, and return class hit count."""
            nonlocal boost_next_step, boost_reason
            if finding is None or not getattr(state, "dedup_repeats", False):
                return 0
            ec = finding.error_class
            cnt = error_class_counts.get(ec, 0) + 1
            error_class_counts[ec] = cnt
            line = f"[{ec}] {finding.rule}"
            if line not in rsi_guardrails:
                rsi_guardrails.append(line)
            if finding.mask_action:
                temp_mask_next.add(finding.mask_action)
            mem_dir = getattr(state, "rsi_memory_dir", None)
            hits = cnt
            should_emit = (cnt == 1)
            if mem_dir is not None:
                is_fresh, disk_hits = _record_learned_rule(ec, finding.rule, memory_dir=mem_dir)
                hits = disk_hits
                should_emit = is_fresh or (cnt == 1)
            if should_emit:
                emit(
                    "rsi/learn",
                    step=cur_step,
                    kind=finding.kind,
                    error_class=ec,
                    rule=finding.rule,
                    hits=hits,
                )
            if (cnt >= 2 or finding.force_boost) and callable(getattr(state, "brain_boost", None)) and boosts_used < int(getattr(state, "brain_boost_max", 2) or 0):
                boost_next_step = True
                boost_reason = f"RSI unstick ({ec})"
            return cnt

        def _blackboard_text() -> str:
            if not getattr(state, "dedup_repeats", False) or (not bb_facts and not bb_failed and not rsi_guardrails):
                return ""
            parts = ["### Working Blackboard (pinned facts across compactions)"]
            if rsi_guardrails:
                parts.append("Active Guardrails (RSI — learned from errors in this turn; OBEY strictly):")
                parts.extend(f"- {item}" for item in rsi_guardrails[-4:])
            if bb_facts:
                parts.append("Verified observations:")
                parts.extend(f"- {item}" for item in bb_facts[-5:])
            if bb_failed:
                parts.append("Failed/empty calls (do NOT repeat):")
                parts.extend(f"- {item}" for item in bb_failed[-4:])
            txt = "\n".join(parts)
            return txt[:1650] if len(txt) > 1650 else txt

        def _record_blackboard(act: str, a, res: str) -> None:
            if not getattr(state, "dedup_repeats", False):
                return
            if act in ("todo_write", "remember") or res.startswith("Notice:"):
                return
            r_clean = str(res or "").strip()
            if not r_clean:
                return
            if r_clean.startswith(("Error:", "(0 matches", "(no output")):
                entry = f"{act}({str(a)[:70]}) -> {r_clean.splitlines()[0][:100]}"
                if entry not in bb_failed:
                    bb_failed.append(entry)
                return
            # Extract Auto-Audit Radar block verbatim if present; otherwise keep concise head
            if "[Auto-Audit Radar]" in r_clean:
                lines = r_clean.splitlines()
                header = lines[0][:140]
                radar_lines = []
                in_radar = False
                for ln in lines:
                    if ln.strip() == "[Auto-Audit Radar]":
                        in_radar = True
                        continue
                    if in_radar:
                        if ln.startswith("- "):
                            radar_lines.append(ln.strip())
                        else:
                            break
                summary = header + (" | " + "; ".join(radar_lines) if radar_lines else "")
            else:
                first_lines = " / ".join(ln.strip() for ln in r_clean.splitlines()[:3] if ln.strip())
                summary = f"{act}({str(a)[:60]}) -> {first_lines[:180]}"
            summary = summary[:950]
            if summary not in bb_facts:
                bb_facts.append(summary)
            state.blackboard_facts = list(bb_facts)

        def _call_key(act: str, a) -> str:
            import json as _json
            try:
                return f"{act}:{_json.dumps(a, sort_keys=True, ensure_ascii=False, default=str)}"
            except Exception:
                return f"{act}:{repr(a)}"

        for _ in range(max_steps):
            step = state.steps_done + 1   # a continued or reused State goes on numbering
            state.steps_done = step
            emit("step/start", step=step)

            # 1. Think (streaming in UI mode: each LLM delta emits assistant/chunk)
            if lifecycle is not None:  # lifecycle: slim old steps if the next prompt is too big
                memory_prompt = lifecycle.before_think(step, prompt_of)
                if lifecycle.overflow:  # even compacted, the prompt would not fit the window
                    answer = (f"Context full: the next prompt needs about {lifecycle.overflow:,} "
                              f"tokens, more than the model's window ({lifecycle.window:,})")
                    emit("turn/end", answer=answer, reason="context_full")
                    return answer
                spent = getattr(llm, 'total_prompt_tokens', 0) + getattr(llm, 'total_completion_tokens', 0)
                if spent >= max_tokens:  # a summary used up the budget: no further call
                    emit("turn/end", answer=f"Token limit ({spent:,} tokens)",
                         reason="token_limit", detail=f"{spent:,}/{max_tokens:,}")
                    return f"Token limit ({spent:,} tokens)"
            history = history_of()
            on_chunk = None
            if on_event is not None:
                on_chunk = lambda text, kind="content": emit("assistant/chunk", step=step, text=text, kind=kind)
            step_llm = llm
            boosted_this_step = False
            if boost_next_step:
                boost_next_step = False
                boost_fn = getattr(state, "brain_boost", None)
                boost_limit = int(getattr(state, "brain_boost_max", 2) or 0)
                if callable(boost_fn) and boosts_used < boost_limit:
                    try:
                        b_llm, b_label = boost_fn()
                    except Exception:
                        b_llm, b_label = None, ""
                    if b_llm is not None:
                        boosts_used += 1
                        boosted_this_step = True
                        step_llm = b_llm
                        emit(
                            "brain/boost",
                            step=step,
                            provider=b_label or type(b_llm).__name__,
                            used=boosts_used,
                            limit=boost_limit,
                            reason=boost_reason or "unstick",
                        )
            bb_txt = _blackboard_text()
            step_memory = (memory_prompt + "\n\n" + bb_txt).strip() if bb_txt else memory_prompt
            if boosted_this_step:
                step_memory = (
                    step_memory
                    + "\n\n### Brain Boost Directive (1-step rescue)\n"
                    "- You were borrowed for ONE decisive step to unstick the local model.\n"
                    "- NEVER call `todo_write` or `remember` on this rescue step.\n"
                    "- If the user's request is underspecified (e.g. asks to create a new document/PPT without topic/audience/outline) "
                    "and no obvious draft is ready, finish directly with `action='done'` asking 2-3 concise clarifying questions grounded in what you see.\n"
                    "- Otherwise execute ONE high-leverage real tool call (e.g. `inspect_pptx`, `bash`, `read_file`) "
                    "using exact verified paths from [Memory]/[Working Blackboard], OR finish directly with `done`."
                ).strip()
            # Dynamic Action Masking & Phase Tool Gating (for constrained-schema local models):
            # - rewrite step after Quality Gate: lock enum to ['done'] so model focuses on citing Blackboard facts
            # - analysis_phase (after substantive material is inspected): mask noisy meta tools (read_skill/todo_write/remember)
            # - cooldown / lock: keep todo_write / remember masked until a real non-meta tool succeeds (and lock for the turn if ever blocked)
            saved_step_fmt = None
            masked_meta = set()
            force_done_only = False
            if getattr(state, "dedup_repeats", False):
                if critique_rewrite_next:
                    force_done_only = True
                    critique_rewrite_next = False
                if todo_cooldown or todo_locked:
                    masked_meta.add("todo_write")
                if remember_cooldown or remember_locked:
                    masked_meta.add("remember")
                if analysis_phase:
                    masked_meta.update(("todo_write", "remember", "read_skill"))
                if temp_mask_next:
                    masked_meta.update(temp_mask_next)
                    temp_mask_next.clear()
            if (
                (force_done_only or masked_meta)
                and isinstance(getattr(step_llm, "response_format", None), dict)
                and isinstance(step_llm.response_format.get("properties"), dict)
                and isinstance(step_llm.response_format["properties"].get("action"), dict)
                and isinstance(step_llm.response_format["properties"]["action"].get("enum"), list)
            ):
                orig_enum = step_llm.response_format["properties"]["action"]["enum"]
                masked_enum = ["done"] if (force_done_only and "done" in orig_enum) else [a for a in orig_enum if a not in masked_meta]
                if masked_enum:
                    saved_step_fmt = step_llm.response_format
                    masked_fmt = dict(saved_step_fmt)
                    masked_props = dict(saved_step_fmt["properties"])
                    masked_props["action"] = {**saved_step_fmt["properties"]["action"], "enum": masked_enum}
                    masked_fmt["properties"] = masked_props
                    step_llm.response_format = masked_fmt
            try:
                reply = think(
                    step_llm, goal, tool_desc, history,
                    skills=skills_prompt,
                    memory=step_memory,
                    on_chunk=on_chunk,
                    prompt_name=prompt_name
                )
            finally:
                if saved_step_fmt is not None:
                    step_llm.response_format = saved_step_fmt
            thought, action, args = reply

            prompt_tokens = getattr(llm, 'total_prompt_tokens', 0)
            completion_tokens = getattr(llm, 'total_completion_tokens', 0)
            last_prompt_tokens = getattr(llm, 'last_prompt_tokens', prompt_tokens)
            tps = getattr(llm, 'last_tps', 0.0)
            total_tokens = prompt_tokens + completion_tokens

            emit("step/think", step=step, name=name, thought=thought,
                 action=action, args=args,
                 tokens_in=prompt_tokens, tokens_out=completion_tokens,
                 last_prompt_tokens=last_prompt_tokens, tps=tps,
                 **({"markup": True} if getattr(reply, "markup", False) else {}))

            # 2. Done?
            if is_done(action):
                if isinstance(args, dict):
                    key = next((k for k in ("answer", "result") if k in args), None)
                    answer = args[key] if key else thought
                else:
                    answer = args if args not in (None, "") else thought
                answer = str(answer)  # the LLM may hand back int/list etc.
                # Quality Gate (local weak models): bounce at most once if a review/audit answer is
                # overly generic despite concrete verified evidence already on the Working Blackboard.
                if (
                    getattr(state, "dedup_repeats", False)
                    and not critique_used
                    and bb_facts
                    and _REVIEW_GOAL_RE.search(str(goal or ""))
                    and len(answer.strip()) < 160
                    and not _EVIDENCE_RE.search(answer)
                ):
                    critique_used = True
                    critique_rewrite_next = True
                    gate_msg = (
                        "Notice (Quality Gate): Your draft answer is too generic and does not cite the concrete "
                        "findings already collected in [Working Blackboard] above. Cite at least 3 specific facts "
                        "(e.g. exact slide numbers, unfilled placeholders, numbering gaps, text-heavy slides, "
                        "or exact file/code issues) with actionable suggestions, then reply with action='done'."
                    )
                    emit("tool/call", step=step, call_id=f"s{step}", name="quality_gate", args={})
                    emit("tool/result", step=step, call_id=f"s{step}", content=gate_msg, is_error=False)
                    add_step(state, thought, "(quality_gate)", {}, gate_msg)
                    continue
                # Build-Punt Quality Gate + Direct RSI: when user explicitly asks to replace/redo/create
                # a deck/file already present in context, reject a generic "please provide details" punt
                # and trigger a 1-step Brain Boost to produce a concrete draft in out/.
                _has_build_ctx = bool(
                    bb_facts
                    or ".pptx" in str(memory_prompt or "").lower()
                    or "recent work" in str(memory_prompt or "").lower()
                    or len(str(conversation or "").strip()) > 40
                )
                if (
                    getattr(state, "dedup_repeats", False)
                    and not build_punt_bounced
                    and _is_premature_build_punt(goal, answer, has_context=_has_build_ctx, ran_build_tool=ran_build_tool)
                ):
                    build_punt_bounced = True
                    from .rsi import CriticFinding as _CF
                    _apply_rsi(
                        _CF(
                            kind="indirect_futile",
                            error_class="premature_punt_on_build",
                            rule=_RSI_RULES["premature_punt_on_build"],
                            force_boost=True,
                        ),
                        step,
                    )
                    punt_msg = (
                        "Notice (Action Critic — Build Punt Rejected): The user already asked you to "
                        "replace/build a new version based on the existing deck/context in [Memory]. "
                        "Do NOT keep asking for generic details — immediately build a concrete draft "
                        "(e.g., write a Python `python-pptx` generator script inside `out/` and run it, "
                        "or inspect the reference deck first if not yet read)."
                    )
                    emit("tool/call", step=step, call_id=f"s{step}", name="action_critic", args={})
                    emit("tool/result", step=step, call_id=f"s{step}", content=punt_msg, is_error=False)
                    add_step(state, thought, "(quality_gate)", {}, punt_msg)
                    continue
                emit("turn/end", answer=answer, reason="done")
                return answer

            # 3. Token budget check (after the call: a run stops within one call)
            if total_tokens >= max_tokens:
                detail = f"{total_tokens:,}/{max_tokens:,}"
                emit("turn/end", answer=f"Token limit ({total_tokens:,} tokens)",
                     reason="token_limit", detail=detail)
                return f"Token limit ({total_tokens:,} tokens)"

            # 4. The model call failed (key, credit, network): stop now, say why
            if action is None and args.get("llm_error"):
                emit("turn/end", answer=args["error"], reason=args.get("stop") or "llm_error")
                return args["error"]

            # 5. Invalid reply: nothing runs; the parse error is the observation
            if action is None:
                invalid += 1
                limit = 3 if args.get("json_syntax") else 2   # broken JSON gets one more try
                if invalid >= limit:
                    answer = f"Stopped after {invalid} invalid replies. Last reply: {thought[:200]}"
                    emit("turn/end", answer=answer, reason="invalid_reply")
                    return answer
                result = f"Error: {args['error']}. Reply with exactly one JSON object."
                emit("tool/result", step=step, call_id=f"s{step}", content=result, is_error=True)
                add_step(state, thought, "(invalid reply)", {}, result)
                continue
            invalid = 0

            # 6. Execute
            call_id = f"s{step}"
            emit("tool/call", step=step, call_id=call_id, name=action, args=args)
            last_s = state.steps[-1] if state.steps else None
            last_real = next((s for s in reversed(state.steps) if s.get("action") not in ("todo_write", "remember")), None)
            dedup = bool(getattr(state, "dedup_repeats", False))
            last_res = str(last_s.get("result") or "") if last_s is not None else ""
            last_real_res = str(last_real.get("result") or "") if last_real is not None else ""
            _never_ran_markers = ("did not run:", "needs approval", "interrupted before this call finished")
            last_never_ran = any(m in last_res for m in _never_ran_markers)
            last_real_never_ran = any(m in last_real_res for m in _never_ran_markers)
            ckey = _call_key(action, args)
            same_3cycle = (
                dedup and action not in ("todo_write", "remember")
                and (
                    (action == "read_skill" and ckey in seen_readonly)
                    or (action in ("read_file", "inspect_pptx", "list_dir") and ckey in seen_readonly)
                    or (ckey in seen_failed_calls)
                )
            )
            same_exact = (
                same_3cycle
                or (
                    dedup and action not in ("todo_write", "remember") and last_real is not None and not last_real_never_ran
                    and last_real.get("action") == action
                    and last_real.get("args") == args
                )
            )
            same_todo_pingpong = (
                dedup and action == "todo_write"
                and (todo_cooldown or (last_todo_payload is not None and args == last_todo_payload))
            )
            same_meta = (
                same_todo_pingpong
                or (
                    dedup and last_s is not None and not last_never_ran
                    and action in ("todo_write", "remember")
                    and last_s.get("action") == action
                )
            )
            pre_finding = (
                _analyze_pre_action(action, args, seen_error_classes=error_class_counts, workspace=_ws_str)
                if dedup else None
            )
            if pre_finding is not None and pre_finding.feedback:
                repeat_streak += 1
                _apply_rsi(pre_finding, step)
                result = pre_finding.feedback
                _record_blackboard(action, args, result)
                if repeat_streak == 2 and callable(getattr(state, "brain_boost", None)) and boosts_used < int(getattr(state, "brain_boost_max", 2) or 0):
                    boost_next_step = True
                    boost_reason = f"RSI pre-action ({pre_finding.error_class})"
            elif same_exact or same_meta:
                repeat_streak += 1
                if action == "todo_write":
                    todo_cooldown = True
                    todo_locked = True
                elif action == "remember":
                    remember_cooldown = True
                    remember_locked = True
                # Pull the actual prior observation of the repeated call (not an unrelated todo_write output!)
                if same_exact:
                    cached = seen_readonly.get(ckey) or seen_failed_calls.get(ckey)
                    if cached:
                        prev_out = cached.strip()[:300]
                    else:
                        prev_out = next(
                            (str(s.get("result") or "").strip()[:300]
                             for s in reversed(state.steps)
                             if s.get("action") == action and s.get("args") == args
                             and not str(s.get("result") or "").startswith("Notice:")),
                            last_real_res.strip()[:300],
                        )
                else:
                    prev_out = next(
                        (str(s.get("result") or "").strip()[:300]
                         for s in reversed(state.steps)
                         if s.get("action") not in ("todo_write", "remember")
                         and not str(s.get("result") or "").startswith("Notice:")),
                        str(last_s.get("result") or "").strip()[:300],
                    )
                if repeat_streak >= 4:
                    # Truly stuck after 4 consecutive identical retries: ask the model once
                    # to summarize what it has actually gathered and where it got stuck,
                    # instead of abruptly dumping a raw loop error.
                    obs_lines = []
                    for idx, s in enumerate(state.steps, 1):
                        rtxt = str(s.get("result") or "").strip()
                        if not rtxt or rtxt.startswith("Notice:"):
                            continue
                        obs_lines.append(f"Step {idx} {s.get('action')}({s.get('args')}): {rtxt[:240]}")
                    summary_obs = "\n".join(obs_lines[-6:]) or f"(last output: {prev_out or 'empty'})"
                    wrap_note = (
                        f"Notice: `{action}` was repeated {repeat_streak + 1} times with no new output. "
                        "Tool calls are now paused for this turn. Reply immediately with action='done' "
                        "summarizing: (1) what you actually found from earlier steps, "
                        "(2) what blocked the remaining step, and (3) concrete next steps or suggestions for the user."
                    )
                    add_step(state, thought, action, args, wrap_note)
                    answer = ""
                    saved_fmt = getattr(llm, "response_format", None)
                    try:
                        if isinstance(saved_fmt, dict) and isinstance(saved_fmt.get("properties"), dict):
                            done_fmt = dict(saved_fmt)
                            done_props = dict(saved_fmt["properties"])
                            done_props["action"] = {"type": "string", "enum": ["done"]}
                            done_fmt["properties"] = done_props
                            llm.response_format = done_fmt
                        w_thought, w_action, w_args = think(
                            llm, goal, tool_desc, history_of(),
                            skills=skills_prompt,
                            memory=memory_prompt,
                            on_chunk=on_chunk,
                            prompt_name=prompt_name,
                        )
                        if is_done(w_action):
                            if isinstance(w_args, dict):
                                key = next((k for k in ("answer", "result") if k in w_args), None)
                                answer = str(w_args[key] if key else w_thought).strip()
                            else:
                                answer = str(w_args if w_args not in (None, "") else w_thought).strip()
                        elif w_thought and not (w_action is None and isinstance(w_args, dict) and w_args.get("llm_error")):
                            answer = str(w_thought).strip()
                    except Exception:
                        answer = ""
                    finally:
                        if hasattr(llm, "response_format"):
                            llm.response_format = saved_fmt
                    if not answer:
                        answer = (
                            f"Paused after repeated `{action}` calls made no further progress.\n"
                            f"Observations gathered so far:\n{summary_obs}"
                        )
                    emit("turn/end", answer=answer, reason="done")
                    return answer
                if repeat_streak == 2 and callable(getattr(state, "brain_boost", None)) and boosts_used < int(getattr(state, "brain_boost_max", 2) or 0):
                    boost_next_step = True
                    boost_reason = "unstick repeated loop"
                if same_meta:
                    if action == "remember":
                        result = (
                            "Notice: `remember` WRITES new notes; it does NOT search memory. "
                            "Your memory is already shown in [Memory] above. Do NOT call `remember` again; "
                            "answer directly with action='done' or inspect files with bash/read_file."
                        )
                    else:
                        result = (
                            "Notice: You already updated the todo list in the previous step. "
                            "Do NOT call todo_write repeatedly; run a real tool action (bash/read_file/list_dir) "
                            "or finish with action='done'."
                        )
                    if dedup:
                        from .rsi import CriticFinding as _CF
                        _apply_rsi(
                            _CF(
                                kind="indirect_futile",
                                error_class="redundant_meta_action",
                                rule=_RSI_RULES["redundant_meta_action"],
                                mask_action=action,
                            ),
                            step,
                        )
                elif repeat_streak == 1:
                    result = (
                        f"Notice: {action}({args}) was already executed above "
                        f"(previous output: {prev_out[:180] or 'empty'}). "
                        "Do NOT repeat the identical call. Change the command/arguments to inspect real content, "
                        "use another tool, or answer with action='done'."
                    )
                elif repeat_streak == 2:
                    result = (
                        f"Notice (Strategy Switch): Repeating `{action}` with the same arguments has been skipped twice "
                        "and will NOT yield new information. Switch to a completely different command or tool "
                        "(e.g., `inspect_pptx` for .pptx files, `ls -la` / `head` / `cat` for project notes, "
                        "or `read_skill` to check tool instructions)."
                    )
                else:
                    result = (
                        f"Notice (Final Retry): `{action}` with the same arguments is blocked. "
                        "Either run a genuinely different command/tool now, or reply with action='done' "
                        "reporting what you found so far and what is blocking the rest."
                    )
            else:
                if action == "todo_write":
                    todo_cooldown = True
                    last_todo_payload = args
                elif action == "remember":
                    remember_cooldown = True
                try:
                    result = execute(action, args, funcs, approve)
                except NeedsApproval:
                    # nobody can say yes here: stop, rather than let the model try one risky
                    # tool after another; -c (with --yes, or in a terminal) continues the task
                    result = (f"Error: '{action}' did not run: it needs approval, "
                              "and there is no terminal to ask")
                    emit("tool/result", step=step, call_id=call_id, content=result, is_error=True)
                    add_step(state, thought, action, args, result)
                    answer = f"Stopped: {action} needs approval, and there is no terminal to ask"
                    emit("turn/end", answer=answer, reason="needs_approval", tool=action)
                    return answer
                post_finding = _analyze_post_action(action, args, result) if dedup else None
                post_cls_hits = _apply_rsi(post_finding, step) if post_finding is not None else 0
                if action not in ("todo_write", "remember"):
                    is_bad_out = str(result or "").startswith(("Error:", "(0 matches", "(no output", "Notice:"))
                    if post_finding is not None and post_cls_hits >= 2:
                        # Repeating the SAME error class (even with tweaked args/content) is a real stall!
                        repeat_streak += 1
                    elif not is_bad_out:
                        repeat_streak = 0
                        if not boosted_this_step:
                            todo_cooldown = False
                            remember_cooldown = False
                        if action in ("write_file", "edit_file", "run_python") or (
                            action == "bash" and any(tok in str(args.get("cmd", "")) for tok in (".pptx", "python", "node ", "pptxgen"))
                        ):
                            ran_build_tool = True
                if result.startswith("Error: unknown tool"):
                    valid = ", ".join(sorted(funcs.keys()) + ["done"])
                    result = f"{result}. Valid actions: {valid}"
                if dedup and not any(m in result for m in _never_ran_markers):
                    if action == "write_file" and not result.startswith("Error:"):
                        # File changed on disk: allow re-reading files & re-running tests/commands
                        seen_readonly = {k: v for k, v in seen_readonly.items() if k.startswith("read_skill:")}
                        seen_failed_calls.clear()
                    elif action in ("read_skill", "read_file", "inspect_pptx", "list_dir"):
                        seen_readonly[ckey] = result
                    elif result.startswith(("Error:", "(0 matches", "(no output")):
                        seen_failed_calls[ckey] = result
                _record_blackboard(action, args, result)
                if (
                    dedup
                    and not result.startswith(("Error:", "(0 matches", "(no output", "Notice:"))
                    and (action == "inspect_pptx" or "[Auto-Audit Radar]" in result)
                ):
                    analysis_phase = True
            failed = result.startswith("Error:")  # tools report failures with this prefix
            emit("tool/result", step=step, call_id=call_id, content=result, is_error=failed)
            if action == "todo_write" and not failed:
                emit("todo/write", todos=args.get("todos", []))

            # 7. Update
            add_step(state, thought, action, args, result)

        emit("turn/end", answer=f"Unfinished ({max_steps} steps)", reason="max_steps")
        return f"Unfinished ({max_steps} steps)"
    except BaseException as e:
        if lifecycle is not None:  # lifecycle: a crash or Ctrl-C still leaves a handoff
            lifecycle.end("interrupted" if isinstance(e, KeyboardInterrupt) else "error",
                          f"{type(e).__name__}: {e}")
        raise
