"""The chat with the question policy on: it asks what this applicant's answers leave open and
stops once the decision is settled."""
from pathlib import Path

import pytest

from creditbot import audit, chat, nim, scorer

folder = Path(scorer.__file__).parent / "model"
pytestmark = pytest.mark.skipif(not (folder / "policy.json").exists(), reason="run python -m pipeline.partial first")


@pytest.fixture(autouse=True)
def fresh_log(tmp_path, monkeypatch):
    monkeypatch.delenv("CREDITBOT_ASK_ALL", raising=False)
    monkeypatch.setenv("AUDIT_DB", str(tmp_path / "log.sqlite3"))
    monkeypatch.setattr(audit, "_ready", False)


def answers(down="40%", age="30", job="SAL"):
    vehicle = sorted(chat.load_scorer_for_mode().look["model_price"])[0]
    return {"vehicle": ("value", vehicle), "on_road_price": ("text", "1 lakh"), "down_payment": ("text", down),
            "pincode": ("text", "560002"), "age": ("text", age), "employment": ("value", job),
            "income": ("text", "35k"), "active_loans": ("value", "no")}


def run(given, turn=None):
    """Answer whatever is asked until the chat has enough. Returns (turn, keys in the order asked)."""
    turn = turn or chat.start()
    asked = []
    while turn["stage"] == "asking" and len(asked) < 20:
        key = turn["question"]["key"]
        asked.append(key)
        kind, value = given[key]
        turn = chat.answer(turn["state"], **{kind: value})
    return turn, asked


def test_a_safe_applicant_is_settled_early():
    turn, asked = run(answers(down="45%"))
    assert turn["stage"] == "review"
    assert len(asked) < 8 and "age" in asked
    assert asked.index("on_road_price") < asked.index("down_payment")
    out = chat.submit(turn["state"])
    assert out["decision"] in ("approved", "declined")
    assert (out["probability"] >= out["threshold"]) == (out["decision"] == "declined")
    assert out["questions_answered"] == len(asked)


def test_settled_means_the_rest_rarely_changes_it():
    # answering everything afterwards should give the same decision for these applicants
    for down in ("10%", "25%", "45%"):
        turn, _ = run(answers(down=down))
        early = chat.submit(turn["state"])["decision"]
        while turn["can_add"]:
            key = turn["can_add"][0]["key"]
            turn = chat.edit(turn["state"], key)
            turn, _ = run(answers(down=down), turn)
        assert chat.submit(turn["state"])["decision"] == early


def test_skipped_questions_can_still_be_added():
    turn, asked = run(answers(down="45%"))
    assert {c["key"] for c in turn["can_add"]} == set(chat.order) - set(asked)
    key = turn["can_add"][0]["key"]
    more = chat.edit(turn["state"], key)
    assert more["stage"] == "asking" and more["question"]["key"] == key
    kind, value = answers(down="45%")[key]
    after = chat.answer(more["state"], **{kind: value})
    assert key in chat.unseal(after["state"])["a"]
    sid = chat.unseal(after["state"])["sid"]
    assert any(e["kind"] == "answer_added" for e in audit.session_events(sid)["events"])


def test_progress_never_goes_back_while_asking():
    turn = chat.start()
    seen = [turn["progress"]["settled"]]
    given = answers(down="12%")
    while turn["stage"] == "asking":
        kind, value = given[turn["question"]["key"]]
        turn = chat.answer(turn["state"], **{kind: value})
        seen.append(turn["progress"]["settled"])
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_result_without_a_down_payment_has_no_slider():
    state = chat.unseal(chat.start()["state"])
    state["a"] = {"age": 30, "pincode": "560002"}
    state["want"] = []
    token = chat.seal(state)
    if chat.next_key(state) is None:
        out = chat.submit(token)
        assert out["what_if"] is None and chat.simulate(token, 20000) is None
    else:
        assert chat.submit(token) is None  # not settled yet, so no decision


def test_under_18_still_stops():
    given = answers(age="16")
    turn, asked = run(given)
    assert turn["stage"] == "ineligible" and asked[-1] == "age"


def test_plain_answer_skips_the_language_model(monkeypatch):
    monkeypatch.setattr(nim, "available", lambda: True)
    calls = []
    monkeypatch.setattr(nim, "complete", lambda *a, **k: calls.append(1) or None)
    turn = chat.start()
    state = chat.unseal(turn["state"])
    key = turn["question"]["key"]
    plain = {"on_road_price": "100000", "pincode": "560002", "age": "30", "active_loans": "no",
             "employment": "salaried", "income": "35000"}
    if key not in plain:
        turn = chat.edit(turn["state"], "pincode")
        key = "pincode"
    out = chat.answer(turn["state"], text=plain[key])
    assert key in chat.unseal(out["state"])["a"] and not calls
    assert state["sid"] == chat.unseal(out["state"])["sid"]
    # a longer message still goes to the language model
    chat.answer(out["state"], text="hmm let me think about that one for a second")
    assert calls
