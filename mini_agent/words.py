"""Words for the few checks that read what people and models write.

mini_agent ships English words for these checks. To make them work in another language, add
your own words in words.json in mini_agent's folder (~/.mini_agent, or $MINI_AGENT_HOME): a JSON
object that maps a check's name to a list of entries, for example

    {"greeting": ["hola", "bonjour"], "review_request": ["revisa", "relis"]}

Each entry is a regular expression (Python syntax; a plain word or phrase works as it is), and
case is ignored. Your entries are added to the built-in ones; they never replace them. Without
the file only the built-in words are used. A file that cannot be used (not JSON, an unknown
check name, an entry that is not a non-empty string or not a valid expression) is reported in
one line on stderr, and only the built-in words are used. The file is read again when it
changes.
"""
import json
import re
import sys
from pathlib import Path
from typing import Optional

from .paths import home

FILE_NAME = "words.json"

# name: (what the check recognizes, the built-in English entries)
CHECKS: dict[str, tuple[str, list[str]]] = {
    "greeting": (
        "a message that is only a greeting (such a turn is not kept in recent work)",
        [r"hi", r"hello", r"hey", r"yo"]),
    "question_in_file": (
        "questions for the user written into a file instead of asked",
        [r"please\s+provide", r"could\s+you\s+provide", r"need\s+more\s+details",
         r"target\s+audience", r"purpose\s+and\s+content\s+of"]),
    "build_request": (
        "a request to create, replace or redo something",
        [r"\b(?:create|make|build|replace|redesign|generate|rewrite)\b.*"
         r"(?:ppt|pptx|slide|deck|script|file)"]),
    "asks_for_details": (
        "an answer that asks the user for details instead of doing the work",
        [r"please\s+provide\s+(?:more\s+)?details", r"to\s+proceed[, ]+.*provide",
         r"need\s+more\s+information\s+about"]),
    "review_request": (
        "a request to review or improve something",
        [r"review", r"audit", r"suggest", r"feedback", r"critique"]),
    "evidence": (
        "a concrete reference in a review's answer (a slide, a line, a file)",
        [r"Slide\s*\d+", r"B[1-9]\b", r"\.pptx", r"\.pdf", r"\.py", r"\.md", r"line\s*\d+",
         r"/Users/", r"/home/"]),
    "placeholder": (
        "placeholder text on a slide",
        [r"\b(?:TODO|TBD|FIXME|XXX)\b"]),
    "sketch_note": (
        "a line of a slide that marks the slide as a sketch (the whole line)",
        [r"placeholder", r"draft"]),
    "not_found": (
        "an answer that says nothing was found (such a turn is not kept in recent work)",
        [r"Stopped repetitive loop", r"Paused after repeated", r"no .* found"]),
}

_loaded: dict = {}          # {(path, file version): the user's entries}
_compiled: dict = {}        # {(name, template, flags, path, file version): pattern}
_warned: set = set()


def path() -> Path:
    """The file with the user's own words"""
    return home() / FILE_NAME


def _version(p: Path):
    """What tells one state of the file from another: None when there is no file"""
    try:
        st = p.stat()
    except FileNotFoundError:
        return None
    except OSError as e:                     # e.g. no permission to look at the folder
        return ("unreadable", str(e))
    return (st.st_mtime_ns, st.st_size)


def _warn(p: Path, version, why: str) -> None:
    key = (str(p), version, why)
    if key not in _warned:
        _warned.add(key)
        print(f"mini_agent: not using {p}: {why}; only the built-in English words are used",
              file=sys.stderr)


def _parse(text: str):
    """(entries by check name, None) or ({}, why the file cannot be used)"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return {}, f"it is not valid JSON (line {e.lineno}, column {e.colno}: {e.msg})"
    if not isinstance(data, dict):
        return {}, "it must be a JSON object that maps check names to lists of words"
    words = {}
    for name, entries in data.items():
        if name not in CHECKS:
            return {}, f"unknown check name {name!r} (the names are: {', '.join(CHECKS)})"
        if not isinstance(entries, list):
            return {}, f"{name!r} must be a list of words"
        for i, entry in enumerate(entries, 1):
            if not isinstance(entry, str) or not entry.strip():
                return {}, f"entry {i} of {name!r} is not a word (a string that is not empty)"
            try:
                re.compile(entry)
            except re.error as e:
                return {}, f"entry {i} of {name!r} is not a valid regular expression ({e})"
        words[name] = list(entries)
    return words, None


def user_words() -> dict:
    """The user's entries by check name ({} without a usable file)"""
    p = path()
    version = _version(p)
    key = (str(p), version)
    if key in _loaded:
        return _loaded[key]
    words, why = {}, None
    if isinstance(version, tuple) and version and version[0] == "unreadable":
        why = f"it cannot be read ({version[1]})"
    elif version is not None:
        try:
            text = p.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            why = f"it cannot be read ({e})"
        else:
            words, why = _parse(text)
    if why:
        _warn(p, version, why)
        words = {}
    _loaded.clear()
    _loaded[key] = words
    return words


def entries(name: str) -> list:
    """The built-in entries of a check, then the user's"""
    return list(CHECKS[name][1]) + list(user_words().get(name, []))


def _alternation(items) -> str:
    return "(?:" + "|".join(f"(?:{item})" for item in items) + ")"


def compiled(name: str, template: str = "{words}", flags: int = re.I) -> "re.Pattern":
    """The check's pattern: `template` with {words} replaced by any of the check's entries.

    When the user's entries make the whole pattern invalid (for example a flag such as (?i)
    in the middle of an entry), that is reported once and the built-in entries are used."""
    p = path()
    key = (name, template, flags, str(p), _version(p))
    pattern: Optional[re.Pattern] = _compiled.get(key)
    if pattern is not None:
        return pattern
    try:
        pattern = re.compile(template.replace("{words}", _alternation(entries(name))), flags)
    except re.error as e:
        _warn(p, key[-1], f"its words for {name!r} do not combine into one expression ({e})")
        pattern = re.compile(template.replace("{words}", _alternation(CHECKS[name][1])), flags)
    if len(_compiled) > 256:
        _compiled.clear()
    _compiled[key] = pattern
    return pattern


def load() -> None:
    """Read the user's file now, so a problem with it is reported before work starts"""
    user_words()
