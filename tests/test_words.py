"""The words of the checks that read text: English built in, the user's own added from words.json.

The user's words here are Greek and Russian, so that the repository holds only English and those;
a user's own file may hold any language.
"""
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

from mini_agent import words
from mini_agent.core.agent import rsi
from mini_agent.core.agent.run import run_agent
from mini_agent.core.state import State
from mini_agent.ui import repl as repl_mod

_tick = [0]


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "mini_agent_home"
    h.mkdir()
    monkeypatch.setenv("MINI_AGENT_HOME", str(h))
    return h


def write_words(home: Path, data) -> Path:
    """Write words.json (a dict as JSON, a str as it is), as a new state of the file"""
    p = home / "words.json"
    p.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False),
                 encoding="utf-8")
    _tick[0] += 1
    t = 1_700_000_000_000_000_000 + _tick[0] * 1_000_000_000
    os.utime(p, ns=(t, t))
    return p


def slide_xml(lines):
    ps = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in lines)
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<p:cSld><p:spTree><p:sp><p:txBody>{ps}</p:txBody></p:sp></p:spTree></p:cSld></p:sld>')


def deck(path: Path, slides) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for i, lines in enumerate(slides, 1):
            zf.writestr(f"ppt/slides/slide{i}.xml", slide_xml(lines))
    return path


# --- English: the built-in words, as in 2.1.0 ---------------------------------------------

ENGLISH_2_1_0 = {      # the English part of each pattern in 2.1.0, written out
    "greeting": (r"^(?:hi|hello|hey|yo)[!?.\s]*$", r"^{words}[!?.\s]*$"),
    "question_in_file": (r"(?:please\s+provide|could\s+you\s+provide|need\s+more\s+details|"
                         r"target\s+audience|purpose\s+and\s+content\s+of)", "{words}"),
    "build_request": (r"\b(?:create|make|build|replace|redesign|generate|rewrite)\b.*"
                      r"(?:ppt|pptx|slide|deck|script|file)", "{words}"),
    "asks_for_details": (r"(?:please\s+provide\s+(?:more\s+)?details|to\s+proceed[, ]+.*provide|"
                         r"need\s+more\s+information\s+about)", "{words}"),
    "review_request": (r"review|audit|suggest|feedback|critique", "{words}"),
    "evidence": (r"Slide\s*\d+|B[1-9]\b|\.pptx|\.pdf|\.py|\.md|line\s*\d+|/Users/|/home/", "{words}"),
    "placeholder": (r"\b(?:TODO|TBD|FIXME|XXX)\b", "{words}"),
    "not_found": (r"Stopped repetitive loop|Paused after repeated|no .* found", "{words}"),
}

ENGLISH_TEXTS = [
    "hi", "Hello!", "hey ?", "yo...", "hi there", "hello, world", "HEY", "say hi",
    "Please provide the purpose and content of the talk", "Could you provide more?",
    "I need more details", "Target audience: students", "provide it please",
    "Redesign the existing ppt deck", "make a new slide", "rewrite the script file",
    "create something", "build it", "please replace the file",
    "Please provide more details about the audience", "To proceed, please provide the file",
    "I need more information about the venue", "please provide details",
    "Review my slides", "Can you audit this?", "Any feedback?", "critique the plan", "view it",
    "Slide 3 has a typo", "See B2 and B10", "notes.md line 12", "/Users/me/deck.pptx",
    "/home/me/x.py", "file.pdf", "the slides are fine", "B0 and B12",
    "TODO: fix", "tbd later", "FIXME", "xxx", "todos", "TBDs",
    "Stopped repetitive loop after 3 calls", "Paused after repeated errors",
    "no matching file found", "nothing found", "No files were found",
]


@pytest.mark.parametrize("name", sorted(ENGLISH_2_1_0))
def test_the_built_in_words_judge_english_as_2_1_0_did(name, home):
    import re
    old_src, template = ENGLISH_2_1_0[name]
    old = re.compile(old_src, re.I)
    new = words.compiled(name, template)
    for text in ENGLISH_TEXTS:
        if name == "greeting":
            assert bool(new.match(text)) == bool(old.match(text)), text
        else:
            assert [m.group(0) for m in new.finditer(text)] == \
                [m.group(0) for m in old.finditer(text)], text


def test_sketch_notes_and_backup_numbers_in_english_as_2_1_0(home, tmp_path):
    p = deck(tmp_path / "talk.pptx", [
        ["Title", "draft"], ["Results", "Placeholder"], ["Backup B1", "Details"],
        ["Backup B4", "More"], ["Summary", "a draft of it"]])
    out = repl_mod._inspect_pptx_tool(str(p))
    assert "- 'placeholder/draft' markers on: Slide 01, Slide 02" in out
    assert "has B1, B4 (missing B2, B3)" in out


# --- the user's own words make each check work -------------------------------------------

def test_a_greeting_in_the_users_words(home):
    assert not repl_mod._trivial_greeting("Γεια σου!")
    write_words(home, {"greeting": ["γεια σου", "привет"]})
    assert repl_mod._trivial_greeting("Γεια σου!")
    assert repl_mod._trivial_greeting("Привет ?")
    assert repl_mod._trivial_greeting("hello")              # the built-in words still count
    assert not repl_mod._trivial_greeting("Γεια σου, φτιάξε το αρχείο")


def test_questions_written_into_a_file_in_the_users_words(home, tmp_path):
    args = {"path": "/tmp/info.txt", "content": "Παρακαλώ δώστε το κοινό και τον σκοπό."}
    assert rsi.analyze_pre_action("write_file", args, seen_error_classes={},
                                  workspace=str(tmp_path)) is None
    write_words(home, {"question_in_file": ["παρακαλώ δώστε"]})
    finding = rsi.analyze_pre_action("write_file", args, seen_error_classes={},
                                     workspace=str(tmp_path))
    assert finding is not None and finding.error_class == "write_question_to_file"


def test_a_build_request_answered_with_questions_in_the_users_words(home):
    goal, answer = "переделай эту презентацию", "Пожалуйста, уточните цель и аудиторию."
    assert not rsi.is_premature_build_punt(goal, answer, has_context=True, ran_build_tool=False)
    write_words(home, {"build_request": ["переделай"]})
    assert not rsi.is_premature_build_punt(goal, answer, has_context=True, ran_build_tool=False)
    write_words(home, {"build_request": ["переделай"], "asks_for_details": [r"уточните.*цель"]})
    assert rsi.is_premature_build_punt(goal, answer, has_context=True, ran_build_tool=False)


class SeqLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.response_format = None
        self.total_prompt_tokens = self.total_completion_tokens = self.last_prompt_tokens = 0
        self.last_tps = 0.0
        self.model = "stub-local"

    def __call__(self, prompt):
        if not self.replies:
            return json.dumps({"thought": "end", "action": "done", "args": {"answer": "(end)"}})
        return self.replies.pop(0)


def build_punt_run(tmp_path):
    boosts = []
    local = SeqLLM([
        json.dumps({"thought": "ask", "action": "done",
                    "args": {"answer": "Пожалуйста, уточните цель и аудиторию."}}),
        json.dumps({"thought": "finish", "action": "done", "args": {"answer": "Created out/new.py"}}),
    ])
    cloud = SeqLLM([json.dumps({"thought": "draft", "action": "write_file",
                                "args": {"path": "out/new.py", "content": "# new"}})])
    st = State(goal="переделай эту презентацию")
    st.preloaded = True
    st.dedup_repeats = True
    st.rsi_memory_dir = tmp_path / "memory"
    st.brain_boost = lambda: (cloud, "cloud-test")
    st.brain_boost_max = 2
    run_agent(local, {"write_file": lambda path, content: f"Wrote {path}"},
              f"Workspace: {tmp_path}\n", "переделай эту презентацию", max_steps=6, verbose=False,
              memory_prompt="Recent work: slides/deck.pptx", state=st,
              on_event=lambda t, **d: boosts.append(d) if t == "brain/boost" else None)
    return boosts


def test_the_loop_bounces_a_build_request_answered_with_questions_in_the_users_words(home, tmp_path):
    assert build_punt_run(tmp_path / "a") == []
    write_words(home, {"build_request": ["переделай"], "asks_for_details": [r"уточните.*цель"]})
    assert len(build_punt_run(tmp_path / "b")) == 1


def test_a_review_request_and_its_evidence_in_the_users_words(home):
    goal, answer = "έλεγξε τις διαφάνειες", "Η διαφάνεια 3 έχει κενό."
    assert not words.compiled("review_request").search(goal)
    assert not words.compiled("evidence").search(answer)
    write_words(home, {"review_request": ["έλεγξε"], "evidence": [r"διαφάνεια\s*\d+"]})
    assert words.compiled("review_request").search(goal)
    assert words.compiled("evidence").search(answer)
    assert words.compiled("evidence").search("Slide 3 has a gap")      # built-in still counts


def test_the_loop_takes_the_review_words_from_the_word_lists(home, monkeypatch):
    asked = []
    real = words.compiled

    def spy(name, *a, **k):
        asked.append(name)
        return real(name, *a, **k)

    monkeypatch.setattr(words, "compiled", spy)
    run_agent(SeqLLM([json.dumps({"thought": "t", "action": "done", "args": {"answer": "ok"}})]),
              {}, "", "έλεγξε", max_steps=2, verbose=False)
    assert "review_request" in asked and "evidence" in asked


def test_placeholders_and_sketch_notes_on_slides_in_the_users_words(home, tmp_path):
    p = deck(tmp_path / "talk.pptx", [
        ["Τίτλος", "[ΣΥΜΠΛΗΡΩΣΤΕ ημερομηνία]"], ["Αποτελέσματα", "σχέδιο"], ["Περίληψη", "ok"]])
    before = repl_mod._inspect_pptx_tool(str(p))
    assert "Unfilled placeholders" not in before and "markers on" not in before
    write_words(home, {"placeholder": [r"\[ΣΥΜΠΛΗΡΩΣΤΕ[^\]]*\]"], "sketch_note": ["σχέδιο"]})
    after = repl_mod._inspect_pptx_tool(str(p))
    assert "- Unfilled placeholders: Slide 01: [ΣΥΜΠΛΗΡΩΣΤΕ ημερομηνία]" in after
    assert "- 'placeholder/draft' markers on: Slide 02" in after


def test_backup_slides_are_known_by_their_number_whatever_the_label(home, tmp_path):
    p = deck(tmp_path / "talk.pptx", [["Резерв B1", "x"], ["Εφεδρική B4", "y"]])
    assert "has B1, B4 (missing B2, B3)" in repl_mod._inspect_pptx_tool(str(p))


def test_a_not_found_answer_in_the_users_words_is_not_kept(home, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    board = ws / ".mini_agent" / "recent_work.md"
    answer = "Δεν βρέθηκε το αρχείο report.md"
    repl_mod._record_recent_work(ws, "βρες το report.md", ["bash(ls)"], answer)
    assert board.exists()
    board.unlink()
    (home / "recent_work.md").unlink(missing_ok=True)
    write_words(home, {"not_found": ["δεν βρέθηκε"]})
    repl_mod._record_recent_work(ws, "βρες το report.md", ["bash(ls)"], answer)
    assert not board.exists()


# --- a file that cannot be used: one line, then the built-in words ----------------------

BROKEN = [
    ("{\"greeting\": [\"γεια\",", "is not valid JSON"),
    ("[\"γεια\"]", "must be a JSON object"),
    ({"greetings": ["γεια"]}, "unknown check name 'greetings'"),
    ({"greeting": "γεια"}, "'greeting' must be a list of words"),
    ({"greeting": ["γεια", " "]}, "entry 2 of 'greeting' is not a word"),
    ({"greeting": ["γεια", 3]}, "entry 2 of 'greeting' is not a word"),
    ({"greeting": ["(γεια"]}, "entry 1 of 'greeting' is not a valid regular expression"),
    ({"greeting": ["(?P<w>γεια)", "(?P<w>привет)"]}, "do not combine into one expression"),
]


@pytest.mark.parametrize("data,why", BROKEN, ids=[w for _, w in BROKEN])
def test_a_file_that_cannot_be_used_is_one_line_and_the_built_in_words(home, capsys, data, why):
    p = write_words(home, data)
    assert repl_mod._trivial_greeting("hello!")
    assert not repl_mod._trivial_greeting("Γεια!")
    assert not repl_mod._trivial_greeting("привет")
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1, err
    assert err[0].startswith(f"mini_agent: not using {p}: ") and why in err[0], err[0]
    assert err[0].endswith("only the built-in English words are used")
    words.load()
    repl_mod._trivial_greeting("hello")
    assert capsys.readouterr().err == ""                  # once per state of the file


def test_a_folder_in_place_of_the_file_is_one_line(home, capsys):
    (home / "words.json").mkdir()
    assert repl_mod._trivial_greeting("hi")
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "it cannot be read" in err[0], err


def test_no_file_no_message(home, capsys):
    words.load()
    assert repl_mod._trivial_greeting("hi") and not repl_mod._trivial_greeting("γεια")
    assert capsys.readouterr().err == ""


def test_a_file_with_a_byte_order_mark_is_read(home):
    p = home / "words.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"greeting": ["γεια"]}).encode("utf-8"))
    assert repl_mod._trivial_greeting("Γεια!")


def test_a_changed_file_is_read_again(home):
    write_words(home, {"greeting": ["γεια"]})
    assert repl_mod._trivial_greeting("γεια") and not repl_mod._trivial_greeting("привет")
    write_words(home, {"greeting": ["привет"]})
    assert repl_mod._trivial_greeting("привет") and not repl_mod._trivial_greeting("γεια")
    (home / "words.json").unlink()
    assert not repl_mod._trivial_greeting("привет")


def test_the_command_line_runs_normally_with_a_broken_file():
    h = tempfile.mkdtemp()
    mhome = Path(h) / ".mini_agent"
    mhome.mkdir()
    (mhome / "words.json").write_text("{not json", encoding="utf-8")
    env = {"PATH": os.environ.get("PATH", ""), "HOME": h, "USERPROFILE": h,
           "MINI_AGENT_HOME": str(mhome), "PYTHONIOENCODING": "utf-8",
           "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""), "LLM_BACKEND": "offline"}
    r = subprocess.run([sys.executable, "-m", "mini_agent", "Compute 3**7."], env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                       errors="replace", timeout=120, cwd=tempfile.mkdtemp())
    assert r.returncode == 0, r.stderr
    assert "2187" in r.stdout.split("Answer:")[-1]
    notes = [ln for ln in r.stderr.splitlines() if "words.json" in ln]
    assert len(notes) == 1 and "is not valid JSON" in notes[0], r.stderr
