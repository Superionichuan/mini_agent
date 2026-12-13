"""A new recording keeps the agent.md it was made with, so it replays exactly after a later
version changes the built-in agent.md (as the built-in recording does since 2.1.1).

The file goes next to the recording as <name>.agent.md, and only when the agent.md in use is the
one the recording version ships: an agent.md the user edited is a change of the user's own, and
a replay with another agent.md reports it. Appending to a recording leaves that file alone.
"""
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from mini_agent import Agent
from mini_agent.core.prompt import load as prompt_load
from mini_agent.llm import offline
from mini_agent.llm.base import LLMError
from mini_agent.llm.offline import OfflineLLM, RecordingLLM
from test_cli import FakeServer, cli, env_for
from test_harness import J, ScriptedLLM

GOAL = "Compute 947*863 and report it."
REPLIES = [J("calc", {"expr": "947*863"}), J("done", {"answer": "817261"})]
NOTICE = "[offline mode] This prompt was not recorded"


def side_of(path: Path) -> Path:
    return path.with_name(path.stem + ".agent.md")


def record(path: Path, workspace: str = "/tmp/ws_record"):
    events = []
    answer = Agent(llm=RecordingLLM(ScriptedLLM(list(REPLIES)), path), use_memory=False, skills=[],
                   workspace=workspace).run(GOAL, on_event=lambda t, **d: events.append((t, d)))
    return answer, events


def replay(path: Path, workspace: str = "/content/elsewhere"):
    OfflineLLM._cursor.clear()
    events = []
    answer = Agent(llm=OfflineLLM(path), use_memory=False, skills=[], workspace=workspace).run(
        GOAL, on_event=lambda t, **d: events.append((t, d)))
    return answer, events


def no_chunks(events):
    return [(t, d) for t, d in events if t != "assistant/chunk"]


def prompts_with(tmp_path: Path, agent_md: str) -> Path:
    """A copy of the built-in prompts/ with another agent.md"""
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for f in Path(prompt_load.PROMPT_DIR).glob("*.md"):
        (prompts / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    (prompts / "agent.md").write_text(agent_md, encoding="utf-8")
    return prompts


def test_a_new_recording_keeps_the_agent_md_it_was_made_with(tmp_path):
    path = tmp_path / "rec.jsonl"
    assert record(path)[0] == "817261"
    assert side_of(path).read_text(encoding="utf-8") == prompt_load.load_prompt("agent")


def test_a_recording_made_before_the_agent_md_changed_replays_exactly(tmp_path, monkeypatch, capsys):
    # recorded by a version that shipped the agent.md of 2.0.0 ...
    older = offline.DEFAULT_RECORDING.with_name("tutorial.agent.md").read_text(encoding="utf-8")
    assert older != prompt_load.load_prompt("agent")
    with monkeypatch.context() as m:
        m.setattr(prompt_load, "PROMPT_DIR", prompts_with(tmp_path, older))
        m.setattr(offline, "SHIPPED_AGENT_MD_SHA256", hashlib.sha256(older.encode("utf-8")).hexdigest())
        path = tmp_path / "rec.jsonl"
        answer, recorded = record(path)
    assert answer == "817261"
    assert side_of(path).read_text(encoding="utf-8") == older
    # ... replayed by this one: every step exact, no notice
    capsys.readouterr()
    answer, replayed = replay(path)
    assert answer == "817261"
    assert no_chunks(replayed) == no_chunks(recorded)
    assert NOTICE not in capsys.readouterr().err
    # without the file every step is only a near match, and offline mode says so
    side_of(path).unlink()
    answer, _ = replay(path)
    assert answer == "817261"
    assert capsys.readouterr().err.count(NOTICE) == 1


def test_an_agent_md_the_user_edited_is_not_kept(tmp_path, monkeypatch):
    edited = prompt_load.load_prompt("agent") + "Answer in one short sentence.\n"
    monkeypatch.setattr(prompt_load, "PROMPT_DIR", prompts_with(tmp_path, edited))
    path = tmp_path / "rec.jsonl"
    assert record(path)[0] == "817261"
    assert path.exists() and not side_of(path).exists()


def test_appending_leaves_the_agent_md_of_the_first_records(tmp_path):
    path = tmp_path / "rec.jsonl"
    record(path)
    side_of(path).write_text("the agent.md of the first records\n", encoding="utf-8")
    record(path)
    assert side_of(path).read_text(encoding="utf-8") == "the agent.md of the first records\n"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 4


def test_records_of_unknown_origin_get_no_agent_md(tmp_path):
    path = tmp_path / "rec.jsonl"
    record(path)
    side_of(path).unlink()                   # as a recording made before 2.1.1 is
    record(path)
    assert not side_of(path).exists()


def test_a_new_recording_replaces_an_old_agent_md(tmp_path):
    path = tmp_path / "rec.jsonl"
    side_of(path).write_text("left from an earlier recording\n", encoding="utf-8")
    path.write_text("", encoding="utf-8")    # an empty file is a new recording too
    record(path)
    assert side_of(path).read_text(encoding="utf-8") == prompt_load.load_prompt("agent")


def test_a_failed_call_writes_nothing(tmp_path):
    class Failing(ScriptedLLM):
        def call(self, prompt):
            return LLMError("Error: 401 invalid api key")

    path = tmp_path / "rec.jsonl"
    rec = RecordingLLM(Failing([]), path)
    assert isinstance(rec.call("[Goal]\nx\n\n[Steps taken so far]\n(none)"), LLMError)
    assert not path.exists() and not side_of(path).exists()


def test_a_recording_from_the_command_line_keeps_it_and_replays_quietly(tmp_path):
    server = FakeServer([J("calc", {"expr": "3**7"}), J("done", {"answer": "2187"})])
    path = tmp_path / "cli.jsonl"
    try:
        r = cli("Compute 3**7.", env=env_for(server, LLM_RECORD=str(path)))
        assert r.returncode == 0, r.stderr
    finally:
        server.close()
    assert side_of(path).read_text(encoding="utf-8") == prompt_load.load_prompt("agent")
    r = cli("Compute 3**7.", env=env_for(LLM_BACKEND="offline", LLM_RECORDING=str(path)))
    assert r.returncode == 0, r.stderr
    assert "2187" in r.stdout.split("Answer:")[-1]
    assert NOTICE not in r.stdout + r.stderr
