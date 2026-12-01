"""Checks the v6 clean-up post-processing on the four problem complaints from the demo
(screenshots of 2026-11-22). The model is replaced by fixed scores, so only the rules are tested.
Run:  python -m pytest tests"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.pipeline import RoutingEngine, tokenize  # noqa: E402

INST = ["LECO", "MC"]
DEPT = {"LECO": ["Account Issue", "Bill Issue", "General Query", "LECO Service Issue"],
        "MC": ["Engineering", "Health"]}


def engine(score_of):
    """Engine without a model: score_of(text) -> (institution, department, confidence)."""
    e = RoutingEngine.__new__(RoutingEngine)
    e.institutions, e.departments, e.t_joint = INST, DEPT, 0.0

    def scores(hidden, first, last, span):
        inst, dept, conf = score_of(" ".join(e._tokens[span[0]:span[1]]))
        i = {k: (conf if k == inst else 1 - conf) for k in INST}
        d = {k: {x: (conf if (k, x) == (inst, dept) else 0.05) for x in DEPT[k]} for k in INST}
        return i, d
    e._scores = scores
    return e


def spans_of(tokens, parts):
    """parts = list of word lists exactly as the model split them -> token spans."""
    out, pos = [], 0
    for words in parts:
        while tokens[pos:pos + len(words)] != words:
            pos += 1
        out.append((pos, pos + len(words)))
        pos += len(words)
    return out


def run(text, parts, score_of, conf=0.85):
    toks, _ = tokenize(text)
    e = engine(score_of)
    e._tokens = toks
    spans, removed, merged = e._clean(None, None, None, spans_of(toks, parts), toks, conf)
    return [" ".join(toks[a:b]) for a, b in spans], removed, merged


def test_connector_only_part_is_removed():
    # screenshot 1: "In addition," -> the model made "addition ," a part of its own
    text = "There has been no power in our area since this morning. In addition, garbage has not been collected for two weeks."
    parts = [["There", "has", "been", "no", "power", "in", "our", "area", "since", "this", "morning", "."],
             ["addition", ","],
             ["garbage", "has", "not", "been", "collected", "for", "two", "weeks", "."]]
    score = lambda t: ("LECO", "LECO Service Issue", 0.95) if "power" in t else ("MC", "Health", 0.9)
    out, removed, merged = run(text, parts, score)
    assert removed == 1 and len(out) == 2 and out[1].startswith("garbage")


def test_follow_on_part_is_merged():
    # screenshot 4: "garbage not collected, now it smells" is ONE issue
    text = "අපේ පාරේ කසළ සති දෙකක ඉඳන් එකතු කරලා නැහැ, දැන් ගඳ ගහනවා."
    toks, _ = tokenize(text)
    parts = [toks[:toks.index(",")], toks[toks.index(",") + 1:]]
    score = lambda t: ("MC", "Health", 0.95) if "කසළ" in t else ("LECO", "LECO Service Issue", 0.6)
    out, removed, merged = run(text, parts, score)
    assert merged == 1 and len(out) == 1


def test_confident_second_issue_is_kept():
    # a real second issue that is short but confident must NOT be merged
    text = "The street light is not working. Bill is wrong."
    toks, _ = tokenize(text)
    parts = [toks[:toks.index(".") + 1], toks[toks.index(".") + 1:]]
    score = lambda t: ("MC", "Engineering", 0.95) if "light" in t else ("LECO", "Bill Issue", 0.95)
    out, removed, merged = run(text, parts, score)
    assert merged == 0 and len(out) == 2


def test_combined_gate_flags_institution():
    # screenshot 2: a drain complaint sent to LECO General Query with low confidence
    text = "අපේ පාරේ කානු අවහිර වෙලා තියෙන්නේ."
    e = engine(lambda t: ("LECO", "General Query", 0.7))     # 0.7 x 0.7 = 0.49
    e.tags, e.postprocess, e.t_inst, e.t_dept, e.t_joint = ["O", "B", "I"], "none", 0.5, 0.85, 0.5

    def run_model(tokens):
        e._tokens = tokens
        return None, ["B"] + ["I"] * (len(tokens) - 1), None, None, False
    e._run_model = run_model
    sub = e.route(text, False)["sub_complaints"][0]
    assert sub["status"] == "stopped at institution" and sub["needs_verification"] == "institution"
    assert sub["department"] is None and sub["suggested_department"] == "General Query"
    e.t_joint = 0.0                                          # gate off -> routed as before v6
    sub = e.route(text, False)["sub_complaints"][0]
    assert sub["department"] == "General Query" and sub["needs_verification"] == "department"
