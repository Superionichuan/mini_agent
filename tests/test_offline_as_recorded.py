"""Offline mode when the built-in prompts changed after the recording was made.

The built-in recording was made with the agent.md of 2.0.0 (kept next to it as tutorial.agent.md);
2.1.0 changed two lines of agent.md. A prompt nobody changed must replay exactly, without the
near-match notice: it is the first command the README and `mini_agent setup` suggest. A change of
the user's own (agent.md, a skill) still gets the notice.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from mini_agent.core.prompt import load as prompt_load
from mini_agent.llm import offline

NOTICE = "[offline mode] This prompt was not recorded"


def run_offline(task: str, home: Path):
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "USERPROFILE": str(home),
           "MINI_AGENT_HOME": str(home / ".mini_agent"), "PYTHONIOENCODING": "utf-8",
           "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    return subprocess.run([sys.executable, "-m", "mini_agent", "--backend", "offline", task],
                          env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=120, cwd=tempfile.mkdtemp())


def test_offline_mode_knows_the_agent_md_this_version_ships():
    digest = hashlib.sha256(prompt_load.load_prompt("agent").encode("utf-8")).hexdigest()
    assert digest == offline.SHIPPED_AGENT_MD_SHA256, (
        "prompts/agent.md changed: set SHIPPED_AGENT_MD_SHA256 in mini_agent/llm/offline.py to "
        f"{digest}; the built-in recording then still replays through recordings/tutorial.agent.md")


def test_the_recording_keeps_the_agent_md_it_was_made_with():
    then = offline.DEFAULT_RECORDING.with_name("tutorial.agent.md").read_text(encoding="utf-8")
    now = prompt_load.load_prompt("agent")
    assert then != now
    assert offline._pieces(then)[1] == offline._pieces(now)[1]      # the same fields, in order


def test_a_prompt_is_made_again_as_the_older_template_made_it():
    now = 'Goal: {goal}\nTools:\n{tools}\nReply {{"a": 1}}.\nBe brief.\n'
    then = 'Goal: {goal}\nTools:\n{tools}\nReply {{"a": 1}}.\n'
    prompt = now.format(goal="Compute 3**7.", tools="calc(expr)")
    assert offline.as_recorded(prompt, now, then) == then.format(goal="Compute 3**7.", tools="calc(expr)")
    assert offline.as_recorded("Another prompt", now, then) is None
    assert offline.as_recorded(prompt, now, "Goal: {goal}\n") is None          # other fields
    assert offline.as_recorded(prompt + "x", now, then) is None                # not made from `now`


def test_the_first_command_of_the_readme_replays_exactly_and_quietly(tmp_path):
    r = run_offline("Compute 3**7.", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "2187" in r.stdout.split("Answer:")[-1]
    assert NOTICE not in r.stdout + r.stderr


def test_an_agent_md_the_user_edited_gets_the_notice(tmp_path, monkeypatch, capsys):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for f in Path(prompt_load.PROMPT_DIR).glob("*.md"):
        (prompts / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    agent_md = prompts / "agent.md"
    agent_md.write_text(agent_md.read_text(encoding="utf-8") + "Answer in one short sentence.\n",
                        encoding="utf-8")
    monkeypatch.setattr(prompt_load, "PROMPT_DIR", prompts)
    home, work = tmp_path / "home", tmp_path / "work"
    work.mkdir()
    for name, value in (("HOME", home), ("USERPROFILE", home), ("MINI_AGENT_HOME", home / ".mini_agent")):
        monkeypatch.setenv(name, str(value))
    monkeypatch.setenv("LLM_BACKEND", "offline")       # restored afterwards (the CLI sets it)
    monkeypatch.chdir(work)
    from mini_agent.cli.main import main
    assert main(["--backend", "offline", "Compute 3**7."]) == 0
    out = capsys.readouterr()
    assert "2187" in out.out.split("Answer:")[-1]
    assert (out.out + out.err).count(NOTICE) == 1


def test_a_skill_of_the_users_gets_the_notice(tmp_path):
    skill = tmp_path / ".mini_agent" / "skills" / "units"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: units\ndescription: Give every number with its unit.\n"
                                    "---\nWrite the unit after every number.\n", encoding="utf-8")
    r = run_offline("Compute 3**7.", tmp_path)
    assert r.returncode == 0, r.stderr
    assert "2187" in r.stdout.split("Answer:")[-1]
    assert (r.stdout + r.stderr).count(NOTICE) == 1
