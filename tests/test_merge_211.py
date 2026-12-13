"""2.1.1: the 2.0.1 fixes merged into 2.1.0.

2.1.0's think() fills an empty thought from the model's streamed reasoning. It must keep the
parser's result, so a step read from tool-call markup is still marked as such on the screen.
"""
from mini_agent.core.agent.think import think

BAR = "\uff5c"     # the fullwidth bar of DeepSeek's tool-call markup

MARKUP = (f"<{BAR}DSML{BAR}function_calls>\n<{BAR}DSML{BAR}invoke name=\"calc\">"
          f"<{BAR}DSML{BAR}parameter name=\"expr\">3**7</{BAR}DSML{BAR}parameter>"
          f"</{BAR}DSML{BAR}invoke></{BAR}DSML{BAR}function_calls>")


class StreamingLLM:
    """Streams one reasoning chunk, then returns the reply."""

    def __init__(self, reply, reasoning="I should calculate 3**7."):
        self.reply = reply
        self.reasoning = reasoning

    def call_stream(self, prompt, on_chunk):
        on_chunk(self.reasoning, kind="reasoning")
        return self.reply

    def __call__(self, prompt):
        return self.reply


def test_a_markup_step_keeps_its_mark_when_the_thought_comes_from_reasoning():
    seen = []
    result = think(StreamingLLM(MARKUP), "Compute 3**7.", "", [],
                   on_chunk=lambda text, kind="content": seen.append((kind, text)))
    thought, action, args = result
    assert action == "calc" and args == {"expr": "3**7"}
    assert thought == "I should calculate 3**7."
    assert getattr(result, "markup", False) is True
    assert ("reasoning", "I should calculate 3**7.") in seen


def test_a_json_step_is_not_marked_when_the_thought_comes_from_reasoning():
    reply = '{"thought": "", "action": "calc", "args": {"expr": "3**7"}}'
    result = think(StreamingLLM(reply), "Compute 3**7.", "", [],
                   on_chunk=lambda text, kind="content": None)
    thought, action, args = result
    assert action == "calc" and thought == "I should calculate 3**7."
    assert getattr(result, "markup", False) is False


def test_a_markup_step_without_reasoning_is_marked():
    result = think(lambda prompt: MARKUP, "Compute 3**7.", "", [])
    assert result[1] == "calc"
    assert getattr(result, "markup", False) is True
