"""Tests for mini_agent 2.1.0 local-first resilience, Hybrid Brain Boost, Working Blackboard,
Quality Gate, Parallel Action Critic + Direct RSI, Lifecycle anti-inflation, and local inspect_pptx."""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import pytest

from mini_agent.core.agent.agent import Agent
from mini_agent.core.agent.rsi import clear_learned_rules, load_learned_rules
from mini_agent.core.agent.run import run_agent
from mini_agent.core.parser.parse import parse_response
from mini_agent.core.policy import Approval
from mini_agent.core.state import State
from mini_agent.lifecycle import Lifecycle
from mini_agent.llm.backends.ollama import OllamaLLM
from mini_agent.ui import repl as repl_mod


class _SeqLLM:
    """Minimal deterministic LLM stub for harness tests."""

    def __init__(self, replies: list[str], *, response_format: dict | None = None):
        self._replies = list(replies)
        self.response_format = response_format
        self.seen_prompts: list[str] = []
        self.seen_enums: list[list[str]] = []
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_prompt_tokens = 0
        self.last_tps = 0.0
        self.model = "stub-local"

    def __call__(self, prompt: str) -> str:
        self.seen_prompts.append(prompt)
        if isinstance(self.response_format, dict):
            enum = self.response_format.get("properties", {}).get("action", {}).get("enum")
            if isinstance(enum, list):
                self.seen_enums.append(list(enum))
        if not self._replies:
            return json.dumps({"thought": "exhausted", "action": "done", "args": {"answer": "(end)"}})
        return self._replies.pop(0)


def _make_slide_xml(lines: list[str]) -> str:
    ps = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in lines)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f'<p:cSld><p:spTree><p:sp><p:txBody>{ps}</p:txBody></p:sp></p:spTree></p:cSld></p:sld>'
    )


def test_dsml_and_xml_wrapper_stripped_from_thought():
    raw = 'Reasoning text <\uff5cDSML\uff5cfunction_calls><invoke name="bash"><parameter name="cmd">ls</parameter></invoke></\uff5cDSML\uff5cfunction_calls>'
    thought, action, args = parse_response(raw)
    assert action == "bash"
    assert args == {"cmd": "ls"}
    assert "DSML" not in thought
    assert thought == "Reasoning text"


def test_bypass_policy_switches_to_auto():
    asked = []

    def _ask(action, args):
        asked.append(action)
        return "bypass"

    ap = Approval(policy="ask", ask=_ask)
    fn = ap.bind({"bash", "write_file"})
    assert fn("bash", {"cmd": "echo hi"}) is True
    assert ap.policy == "auto"
    assert fn("write_file", {"path": "a.txt", "content": "x"}) is True
    assert asked == ["bash"]


def test_todo_cooldown_survives_failed_tool_and_locks_on_repeat():
    llm = _SeqLLM(
        [
            json.dumps({"thought": "plan", "action": "todo_write", "args": {"todos": [{"content": "step", "status": "in_progress"}]}}),
            json.dumps({"thought": "bad write", "action": "write_file", "args": {"path": "/outside/x.txt", "content": "x = 1"}}),
            json.dumps({"thought": "repeat todo", "action": "todo_write", "args": {"todos": [{"content": "step", "status": "in_progress"}]}}),
            json.dumps({"thought": "run ls", "action": "bash", "args": {"cmd": "ls"}}),
            json.dumps({"thought": "finish", "action": "done", "args": {"answer": "All done"}}),
        ],
        response_format=repl_mod._build_action_schema(["todo_write", "write_file", "bash"]),
    )
    st = State(goal="build files")
    st.preloaded = True
    st.dedup_repeats = True
    ans = run_agent(
        llm,
        {
            "todo_write": lambda todos: "todo updated",
            "write_file": lambda path, content: f"Error: {path} is outside the workspace",
            "bash": lambda cmd: "README.md",
        },
        "Workspace: /ws\n",
        "build files",
        max_steps=8,
        verbose=False,
        state=st,
    )
    assert ans == "All done"
    assert "todo_write" in llm.seen_enums[0]
    assert "todo_write" not in llm.seen_enums[1]
    assert "todo_write" not in llm.seen_enums[2]
    assert "todo_write" not in llm.seen_enums[3]
    assert "todo_write" not in llm.seen_enums[4]


def test_parallel_action_critic_direct_rsi_and_cross_session_memory(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MINI_AGENT_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    mem_dir = tmp_path / "home" / "memory"
    clear_learned_rules(mem_dir)

    write_execs = {"n": 0}
    rsi_events = []
    llm = _SeqLLM(
        [
            json.dumps({
                "thought": "ask via file",
                "action": "write_file",
                "args": {
                    "path": "/tmp/new_ppt_info.txt",
                    "content": "Please provide details about the purpose and content of the new PPT and target audience.",
                },
            }),
            json.dumps({"thought": "ask directly", "action": "done", "args": {"answer": "What topic and audience?"}}),
        ],
        response_format=repl_mod._build_action_schema(["write_file", "bash"]),
    )
    st = State(goal="make a new ppt")
    st.preloaded = True
    st.dedup_repeats = True
    st.rsi_memory_dir = mem_dir

    def _write(path, content):
        write_execs["n"] += 1
        return f"Error: {path} is outside the workspace"

    ans = run_agent(
        llm,
        {"write_file": _write, "bash": lambda cmd: "ok"},
        f"Workspace: {ws}\n",
        "make a new ppt",
        max_steps=6,
        verbose=False,
        state=st,
        on_event=lambda t, **d: rsi_events.append(d) if t == "rsi/learn" else None,
    )
    assert write_execs["n"] == 0
    assert "What topic" in ans
    assert any(e["error_class"] == "write_question_to_file" for e in rsi_events)
    assert "write_file" not in llm.seen_enums[1]
    assert "Active Guardrails (RSI" in llm.seen_prompts[1]
    assert "write_question_to_file" in load_learned_rules(mem_dir)

    ag = Agent(workspace=ws, llm=_SeqLLM([]), use_memory=True, lifecycle=None)
    mem_prompt = ag._get_memory_prompt()
    assert "Learned Guardrails (RSI" in mem_prompt
    assert "write_question_to_file" in mem_prompt


def test_auto_brain_boost_on_repeated_error_class_and_build_punt(tmp_path: Path):
    mem_dir = tmp_path / "memory"
    boosts = []
    local_llm = _SeqLLM([
        json.dumps({"thought": "punt", "action": "done", "args": {"answer": "Please provide more details about the purpose and audience."}}),
        json.dumps({"thought": "finish", "action": "done", "args": {"answer": "Created out/new_deck.py"}}),
    ])
    cloud_llm = _SeqLLM([
        json.dumps({"thought": "build concrete draft", "action": "write_file", "args": {"path": "out/new_deck.py", "content": "# deck"}}),
    ])
    st = State(goal="redesign the existing ppt deck")
    st.preloaded = True
    st.dedup_repeats = True
    st.rsi_memory_dir = mem_dir
    st.brain_boost = lambda: (cloud_llm, "cloud·test")
    st.brain_boost_max = 2
    ans = run_agent(
        local_llm,
        {"write_file": lambda path, content: f"Wrote {path}"},
        f"Workspace: {tmp_path}\n",
        "redesign the existing ppt deck",
        max_steps=6,
        verbose=False,
        memory_prompt="Recent work: slides/deck.pptx",
        state=st,
        on_event=lambda t, **d: boosts.append(d) if t == "brain/boost" else None,
    )
    assert len(boosts) == 1
    assert "out/new_deck.py" in ans
    assert "premature_punt_on_build" in load_learned_rules(mem_dir)


def test_lifecycle_skips_compaction_that_would_inflate_tokens(tmp_path: Path):
    events = []

    class _SmallCtx:
        context_limit = 1000

        def __call__(self, prompt: str) -> str:
            return "- short summary"

    lc = Lifecycle(workspace=tmp_path, llm=_SmallCtx(), compact_at=0.20, compact_to=0.10, keep_steps=2)
    st = State(goal="short goal")
    st.steps = [
        {"thought": "t1", "action": "todo_write", "args": {"todos": [{"content": "a", "status": "in_progress"}]}, "result": "ok"},
        {"thought": "t2", "action": "write_file", "args": {"path": "/tmp/a"}, "result": "Error: outside"},
        {"thought": "t3", "action": "bash", "args": {"cmd": "ls"}, "result": "f1\nf2"},
        {"thought": "t4", "action": "bash", "args": {"cmd": "pwd"}, "result": "/ws"},
    ]
    lc.attach(lambda t, **d: events.append((t, d)), st)
    lc.start("short goal")
    # Pre-seed an existing handoff (simulating a subsequent compaction pass)
    (tmp_path / ".mini_agent" / "handoff.md").write_text("# Handoff\nStatus: open\n", encoding="utf-8")
    lc.before_think(5, lambda m: f"{m}\n" + "x" * 600 + "\n" + str(st.steps))
    assert [d for t, d in events if t == "context/compact"] == []


def test_local_inspect_pptx_radar_and_wildcard(tmp_path: Path):
    old_p = tmp_path / "deck_v1.pptx"
    new_p = tmp_path / "deck_v2.pptx"
    with zipfile.ZipFile(old_p, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", _make_slide_xml(["Old Deck"]))
    with zipfile.ZipFile(new_p, "w") as zf:
        zf.writestr("ppt/slides/slide1.xml", _make_slide_xml(["Title Slide", "draft", "TODO fix email"]))
        zf.writestr("ppt/slides/slide2.xml", _make_slide_xml(["Backup B1", "Details"]))
        zf.writestr("ppt/slides/slide3.xml", _make_slide_xml(["Backup B4", "More"]))
    os.utime(old_p, (1_700_000_000, 1_700_000_000))
    os.utime(new_p, (1_800_000_000, 1_800_000_000))

    out = repl_mod._inspect_pptx_tool(str(tmp_path / "*.pptx"))
    assert "inspecting latest:" in out
    assert "[Auto-Audit Radar]" in out
    assert "TODO" in out
    assert "missing B2, B3" in out
    assert "Speaker notes present: 0/3 slides" in out
    assert "- Slide index: S01:Title Slide; S02:Backup B1; S03:Backup B4" in out


def test_ollama_payload_includes_num_ctx_and_response_format():
    llm = OllamaLLM(model="qwen2.5:7b", context_limit=8192, response_format={"type": "object"}, stream=True)
    payload = llm._payload("hello", stream=True)
    assert payload["stream"] is True
    assert payload["options"]["num_ctx"] == 8192
    assert payload["format"] == {"type": "object"}
