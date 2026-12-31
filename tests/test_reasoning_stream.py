"""Thinking reaches the displays and the journal however a Responses or chat gateway spells it."""
from __future__ import annotations

import io
import json

import pytest

from fakes import load_runtime, make_session
from freehand.ui import JsonEvents

CREATED = {"type": "response.created", "response": {"id": "r"}}
COMPLETED = {"type": "response.completed", "response": {"output": []}}


def raw(kind, **fields):
    return {"type": f"response.reasoning_text.{kind}", **fields}


def summary(kind, **fields):
    return {"type": f"response.reasoning_summary_{kind}", **fields}


def item(**fields):
    return {"type": "reasoning", **fields}


def item_done(**fields):
    return {"type": "response.output_item.done", "item": item(**fields)}


def sse(events):
    return io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))


@pytest.fixture()
def run(tmp_path, monkeypatch):
    """Send one model call through the provider's parser: (`--json` thinking text, journaled thoughts, reply)."""
    mod = load_runtime(make_session(tmp_path, "https://example.invalid/v1", auth="none"))
    agent = mod.Agent(tmp_path / "session")
    agent.start()
    agent.log_to_stderr = False
    agent.journal("user", text="hi")

    def call(parse):
        out = io.StringIO()
        agent.observer = JsonEvents(out)
        monkeypatch.setattr(agent.provider, "send", lambda *a: parse(mod._providers, agent))
        reply = agent.call_model()
        shown = [json.loads(line) for line in out.getvalue().splitlines()]
        records = [json.loads(line) for line in (agent.log_dir / "journal.jsonl").read_text("utf-8").splitlines()]
        return ("".join(e["delta"] for e in shown if e["type"] == "reasoning"),
                [r["text"] for r in records if r["kind"] == "reasoning"], reply["output"])
    return call


@pytest.fixture()
def responses(run):
    def call(*events):
        # A WebSocket chain passes several responses to one call, so each terminal event ends one parse.
        def parse(providers, agent):
            stream, out = sse(events), {}
            for _ in range(sum(e["type"] in ("response.completed", "response.incomplete") for e in events)):
                out = providers.read_stream(stream, agent._on_stream)
            return out
        return run(parse)[:2]
    return call


@pytest.fixture()
def chat(run):
    def call(*deltas):
        chunks = [{"choices": [{"delta": d}]} for d in deltas]
        chunks.append({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
        return run(lambda providers, agent: providers.Chat().read_stream(sse(chunks), agent))
    return call


def test_raw_reasoning_is_shown_and_journaled_once(responses):
    done = item_done(summary=[{"type": "summary_text", "text": "look around"}])
    final = {"type": "response.completed", "response": {"output": [done["item"]]}}
    assert responses(CREATED, raw("delta", delta="look "), raw("delta", delta="around"),
                     raw("done", text="look around"), done, final) == ("look around", ["look around"])


def test_raw_reasoning_without_a_done_event_is_journaled(responses):
    assert responses(CREATED, raw("delta", delta="a"), item_done(), COMPLETED) == ("a", ["a"])


@pytest.mark.parametrize("events,expected", [
    ([summary("text.delta", delta="short"), raw("delta", delta="long"), raw("done", text="long"),
      summary("text.done", text="short"), summary("part.done")], "short"),
    ([raw("delta", delta="long"), summary("text.delta", delta="short"), summary("text.done", text="short"),
      summary("part.done"), raw("done", text="long")], "long"),
])
def test_the_first_channel_wins_when_a_gateway_sends_both(responses, events, expected):
    assert responses(CREATED, *events, item_done(), COMPLETED) == (expected, [expected])


def test_a_chained_response_can_switch_channels(responses):
    assert responses(CREATED, summary("text.delta", delta="one"), summary("part.done"), item_done(), COMPLETED,
                     CREATED, raw("delta", delta="two"), raw("done", text="two"), item_done(), COMPLETED,
                     CREATED, item_done(summary=[{"text": "three"}]), COMPLETED,
                     ) == ("onetwothree", ["one", "two", "three"])


@pytest.mark.parametrize("events", [
    [raw("done", text="one"), raw("done", text="two")],
    [summary("text.done", text="one"), summary("part.done"), summary("text.done", text="two"), summary("part.done")],
])
def test_done_text_is_used_when_there_were_no_deltas(responses, events):
    assert responses(CREATED, *events, item_done(summary=[{"text": "one"}, {"text": "two"}]),
                     COMPLETED) == ("onetwo", ["one", "two"])


@pytest.mark.parametrize("fields", [
    {"summary": [{"type": "summary_text", "text": "one"}, {"type": "summary_text", "text": "two"}],
     "content": [{"type": "reasoning_text", "text": "raw"}]},
    {"summary": [], "content": [{"type": "reasoning_text", "text": "one"}, {"type": "reasoning_text", "text": "two"}]},
])
@pytest.mark.parametrize("last", ["response.completed", "response.incomplete"])
@pytest.mark.parametrize("with_item_done", [True, False])
def test_the_reasoning_item_is_used_when_nothing_streamed(responses, fields, last, with_item_done):
    events = [item_done(**fields)] if with_item_done else []
    assert responses(CREATED, *events, {"type": last, "response": {"output": [item(**fields)]}},
                     ) == ("onetwo", ["one", "two"])


def test_an_item_without_deltas_does_not_hide_a_later_one_that_streams(responses):
    assert responses(CREATED, item_done(summary=[{"text": "one"}]), raw("delta", delta="two"),
                     raw("done", text="two"), item_done(content=[{"text": "two"}]),
                     COMPLETED) == ("onetwo", ["one", "two"])


def test_a_replayed_item_is_shown_once(responses):
    done = {**item_done(summary=[{"text": "one"}]), "output_index": 0}
    assert responses(CREATED, done, done, COMPLETED) == ("one", ["one"])


def test_encrypted_reasoning_shows_nothing(responses):
    assert responses(CREATED, item_done(summary=[], encrypted_content="enc"), COMPLETED) == ("", [])


def test_chat_stream_reads_reasoning_text(chat):
    shown, journal, reply = chat({"reasoning_text": "look "}, {"reasoning_text": "around"})
    assert (shown, journal, reply["reasoning_content"]) == ("look around", ["look around"], "look around")


def test_chat_stream_shows_reasoning_details(chat):
    details = [{"index": 0, "type": "reasoning.text", "text": "look "},
               {"index": 0, "type": "reasoning.text", "text": "around", "signature": "sig"},
               {"index": 1, "type": "reasoning.summary", "summary": "!"},
               {"index": 2, "type": "reasoning.encrypted", "data": "enc"}]
    shown, journal, reply = chat(*({"reasoning_details": [d]} for d in details))
    assert (shown, journal) == ("look around!", ["look around!"])
    assert "reasoning_content" not in reply and [d["type"] for d in reply["reasoning_details"]] == [
        "reasoning.text", "reasoning.summary", "reasoning.encrypted"]


@pytest.mark.parametrize("deltas", [
    [{"reasoning": "a", "reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "a"}]}],
    [{"reasoning": "a"}, {"reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "a"}]}],
    [{"reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "a"}]}, {"reasoning": "a"}],
])
def test_chat_stream_does_not_double_text_sent_in_both_fields(chat, deltas):
    shown, journal, reply = chat(*deltas)
    assert (shown, journal, reply["reasoning_content"]) == ("a", ["a"], "a")


def test_chat_json_reply_keeps_reasoning_text():
    from freehand.runtime import providers
    reply = {"choices": [{"message": {"content": "ok", "reasoning_text": "thought"}, "finish_reason": "stop"}]}
    assert providers.Chat().from_json(reply)["output"]["reasoning_content"] == "thought"
