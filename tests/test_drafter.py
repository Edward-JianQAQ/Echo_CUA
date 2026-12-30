"""The drafter: what is drafted for each verification pass of a request, and what joins the intra-task history.

* episodes: the responses of one task, with a token cap per episode and least-recently-used eviction of episodes;
* the response boundary: stop tokens, max_tokens, min_tokens, and which responses join the history;
* request rules: which requests are drafted at all;
* each pass: a hybrid speculation tree when 16 positions fit, a chain from intra-task history near the output and
  context limits, or nothing;
* recycled drafts: the tokens of a cancelled trial are offered first, as chains, while the new output equals them;
* several requests per pass: ``propose_many`` gives every request the draft that ``propose`` gives it.

A tiny random GRU and synthetic acceptance rates stand in for the trained files.
"""
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ.get("ECHOTREE_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import echotree_fakes as fakes  # noqa: E402
from echotree.drafter import (CallParams, Chain, Drafter, EpisodeStore, MemoryIndex, TreeSpec,  # noqa: E402
                              bounded_reply)
from echotree.drafter.request import SAMPLED_VERIFICATION_ENV  # noqa: E402

STOP = fakes.STOP
RESPONSE = tuple(range(1000, 1060)) + (STOP,)
SHORTLIST = list(range(1000, 1600, 3))
params = fakes.call_params


def history(call):
    return call.memory.tokens.tolist()


# ---- episodes -------------------------------------------------------------------------------------------------------
def test_episode_store_token_cap_and_lru():
    store = EpisodeStore(max_episodes=2, max_tokens=5)
    for response in ((1, 2, 3), (4, 5), (6,)):
        store.begin(1, "a", "task")
        store.finish(1, "a", response)
    assert store.replies("a") == ((4, 5), (6,))             # the oldest response left when the episode passed 5 tokens
    store.begin(2, "a", "task")                             # "a" serves a request while "b" comes and goes
    store.begin(3, "b", "task")
    store.finish(3, "b", (9,))
    store.finish(2, "a", ())
    store.begin(4, "c", "task")                             # a third episode: "b", the least recently used one, goes
    assert store.replies("b") == () and store.replies("a") == ((4, 5), (6,)) and len(store) == 2
    fakes.raises(ValueError, store.begin, 5, "c", "another task")
    fakes.raises(RuntimeError, store.reset, "c")            # request 4 is still open
    store.begin(5, "a", "task")
    fakes.raises(RuntimeError, store.begin, 6, "d", "task")     # every kept episode has an open request
    store.finish(4, "c", ())
    store.finish(5, "a", ())
    store.reset()
    assert len(store) == 0
    fakes.raises(ValueError, EpisodeStore, 0)
    fakes.raises(ValueError, EpisodeStore, 4, 0)


def test_episodes_are_separate_and_a_request_sees_the_history_at_its_start():
    drafter = fakes.make_drafter()
    fakes.commit(drafter, "ep1", (5, 6, STOP))
    fakes.commit(drafter, "ep2", (8, 9, STOP))
    first = drafter.begin_call("ep1", params(), prompt_len=100)
    assert history(first) == MemoryIndex.from_replies([(5, 6, STOP)]).tokens.tolist()
    fakes.commit(drafter, "ep1", (7, STOP))                 # another request of the episode finishes meanwhile
    assert history(first) == MemoryIndex.from_replies([(5, 6, STOP)]).tokens.tolist()
    second = drafter.begin_call("ep1", params(), prompt_len=100)
    assert history(second) == MemoryIndex.from_replies([(5, 6, STOP), (7, STOP)]).tokens.tolist()
    fakes.raises(RuntimeError, drafter.begin_episode)       # requests are open
    drafter.abort_call(first)
    drafter.abort_call(second)
    drafter.reset("ep1")
    assert drafter.store.replies("ep1") == () and drafter.store.replies("ep2") == ((8, 9, STOP),)
    drafter.begin_episode()                                 # forgets every episode
    call = drafter.begin_call("ep2", params(), prompt_len=100)
    assert history(call) == MemoryIndex.from_replies([]).tokens.tolist()


def test_begin_call_checks_its_arguments():
    drafter = fakes.make_drafter()
    fakes.raises(ValueError, drafter.begin_call, "", params(), prompt_len=100)
    fakes.raises(ValueError, drafter.begin_call, 7, params(), prompt_len=100)
    fakes.raises(TypeError, drafter.begin_call, "ep", dict(max_tokens=5), prompt_len=100)
    fakes.raises(ValueError, drafter.begin_call, "ep", params(), prompt_len=-1)
    fakes.raises(ValueError, drafter.begin_call, "ep", params(), prompt_len=1.5)
    drafter.begin_call("ep", params(), prompt_len=0, task="a")
    fakes.raises(ValueError, drafter.begin_call, "ep", params(), prompt_len=0, task="b")     # one episode, one task
    fakes.raises(ValueError, Drafter, fakes.acceptance_table(), [1.0] * 5, [0.0] * 5)        # costs for 0..15 drafts


# ---- the response boundary ------------------------------------------------------------------------------------------
def test_response_boundary():
    four = params(4)
    assert bounded_reply((1, 2), four) == ((1, 2), None)                            # still running
    assert bounded_reply((1, STOP, 3, 4, 5), four) == ((1, STOP), "stop")           # tokens past the stop are dropped
    assert bounded_reply((1, 2, 3, 4, 5), four) == ((1, 2, 3, 4), "length")
    assert bounded_reply((1, 2, 3, STOP), four) == ((1, 2, 3, STOP), "stop")
    least = CallParams(max_tokens=4, stop_ids={STOP}, min_tokens=3)
    assert bounded_reply((1, STOP), least) == ((1, STOP), None)                     # a stop token before min_tokens
    assert bounded_reply((1, STOP, STOP, 9), least) == ((1, STOP, STOP), "stop")
    strings = CallParams(max_tokens=4, stop_ids={STOP}, string_stop=True)
    assert bounded_reply((1, STOP), strings) == ((1, STOP), None)                   # the end is not known from ids
    assert bounded_reply(tuple(range(50)), CallParams(max_tokens=None)) == (tuple(range(50)), None)
    fakes.raises(ValueError, bounded_reply, (1, -1), four)
    fakes.raises(ValueError, CallParams, max_tokens=0)
    fakes.raises(ValueError, CallParams, max_tokens=2.0)


def test_which_responses_join_the_history():
    drafter = fakes.make_drafter()
    call = drafter.begin_call("ep", params(), prompt_len=100)
    assert drafter.propose(call, (5, 6, STOP, 9, 9)) is None                    # the response has ended: no draft
    assert drafter.finish_call(call, (5, 6, STOP, 9, 9)) == (5, 6, STOP)        # it joins up to its stop token
    assert fakes.commit(drafter, "ep", (5, 6, 7), max_tokens=3) == (5, 6, 7)    # ended by max_tokens: joins
    assert fakes.commit(drafter, "ep", (5, 6), max_tokens=3) == ()              # did not end: does not join
    call = drafter.begin_call("ep", params(), prompt_len=100)
    drafter.abort_call(call)                                                    # aborted: does not join
    fakes.raises(RuntimeError, drafter.finish_call, call, (1, STOP))
    fakes.raises(RuntimeError, drafter.abort_call, call)
    fakes.raises(RuntimeError, drafter.propose, call, (1,))
    strings = CallParams(max_tokens=10, stop_ids={STOP}, string_stop=True, draftable=False)
    call = drafter.begin_call("ep", strings, prompt_len=100)
    assert drafter.propose(call, (5, 6)) is None
    assert drafter.finish_call(call, (5, 6, STOP)) == ()                        # stop strings: never joins
    assert drafter.store.replies("ep") == ((5, 6, STOP), (5, 6, 7))


# ---- which requests are drafted -------------------------------------------------------------------------------------
def test_request_rules():
    plain = dict(temperature=0.0, max_tokens=100, stop_token_ids=[], all_stop_token_ids={STOP}, ignore_eos=False,
                 stop=None, logprobs=None, prompt_logprobs=None, min_tokens=0)

    def rules(model_stop_ids=(), **changes):
        return CallParams.from_sampling_params(SimpleNamespace(**{**plain, **changes}), model_stop_ids)
    with fakes.environment(**{SAMPLED_VERIFICATION_ENV: None}):
        greedy = rules()
        assert greedy.draftable and not greedy.logprobs and not greedy.string_stop
        assert greedy.stop_ids == {STOP} and greedy.max_tokens == 100 and greedy.min_tokens == 0
        assert rules((7,), stop_token_ids=[8]).stop_ids == {STOP, 7, 8}
        for change in (dict(temperature=0.7), dict(repetition_penalty=1.1), dict(presence_penalty=0.5),
                       dict(frequency_penalty=0.5), dict(min_p=0.1), dict(min_tokens=2), dict(logit_bias={1: 1.0}),
                       dict(bad_words=["x"]), dict(allowed_token_ids=[1, 2]), dict(structured_outputs="json"),
                       dict(logits_processors=[len])):
            assert not rules(**change).draftable, change
        strings = rules(stop=["\n"])
        assert strings.string_stop and not strings.draftable
        assert rules(logprobs=5).logprobs and rules(prompt_logprobs=0).logprobs and rules(logprobs=5).draftable
        endless = rules((STOP,), ignore_eos=True, stop_token_ids=[7])
        assert endless.stop_ids == {7} and not endless.draftable


def test_requests_that_are_not_plain_decoding_get_no_draft():
    drafter = fakes.make_drafter(fakes.tiny_gru())
    fakes.commit(drafter, "ep", RESPONSE)
    call = drafter.begin_call("ep", CallParams(max_tokens=2048, stop_ids={STOP}, draftable=False), prompt_len=100)
    assert drafter.propose(call, RESPONSE[:20]) is None
    call = drafter.begin_call("ep", params(), prompt_len=100)
    assert isinstance(drafter.propose(call, RESPONSE[:20]), TreeSpec)
    fakes.raises(ValueError, drafter.propose, call, ())             # drafting starts after the first output token


# ---- trees, chains near the limits, nothing -------------------------------------------------------------------------
def test_hybrid_tree_without_history_is_the_gru_chain_and_first_tokens():
    gru = fakes.tiny_gru()
    hybrid, history_only = fakes.make_drafter(gru), fakes.make_drafter()
    output = (101, 102, 103, 104)                   # no earlier response, and the last token is new: nothing to copy
    draft = hybrid.propose(hybrid.begin_call("ep", params(), prompt_len=100), output)
    chain, first_tokens = gru.propose(output)
    others = [token for token in first_tokens if token != chain[0]][:11]
    assert draft.tok == (104, chain[0], *others, *chain[1:]) and draft.n_valid == 16
    assert draft.depth == (0,) + (1,) * 12 + (2, 3, 4) and draft.parent == (-1,) + (0,) * 12 + (1, 13, 14)
    fakes.check_tree(draft)
    assert history_only.propose(history_only.begin_call("ep", params(), prompt_len=100), output) is None


def test_hybrid_tree_copies_the_history_and_verifies_losslessly():
    gru = fakes.tiny_gru()
    hybrid, history_only = fakes.make_drafter(gru), fakes.make_drafter()
    for drafter in (hybrid, history_only):
        fakes.commit(drafter, "ep", RESPONSE)
    call, alone = (d.begin_call("ep", params(), prompt_len=100) for d in (hybrid, history_only))
    for p in (1, 5, 30, 45):
        draft = hybrid.propose(call, RESPONSE[:p])
        fakes.check_tree(draft)
        assert draft.n_valid == 16 and draft.tok[0] == RESPONSE[p - 1]         # 15 real nodes under the last token
        # a target that repeats the earlier response: one pass accepts 11 copied tokens and adds one more
        top1 = [RESPONSE[p + draft.depth[i]] if draft.path_tokens(i) == RESPONSE[p:p + draft.depth[i]] else 7
                for i in range(16)]
        emitted, path = draft.walk(top1)
        assert emitted == RESPONSE[p:p + 12] == fakes.sequential_decode(draft, top1) and len(path) == 12
        assert len(draft.accept(gru.propose(RESPONSE[:p])[0])) == 5             # the GRU's chain is in the tree too
        # without a GRU the tree is the copied continuation alone
        copied = history_only.propose(alone, RESPONSE[:p])
        assert copied.tok == (RESPONSE[p - 1],) + RESPONSE[p:p + 15] and copied.parent == tuple(range(-1, 15))


def test_tree_needs_16_tokens_of_output_room():
    hybrid, history_only = fakes.make_drafter(fakes.tiny_gru()), fakes.make_drafter()
    for drafter in (hybrid, history_only):
        fakes.commit(drafter, "ep", RESPONSE)

        def draft(max_tokens, output=RESPONSE[:20], episode="ep"):
            call = drafter.begin_call(episode, params(max_tokens), prompt_len=100)
            try:
                return drafter.propose(call, output)
            finally:
                drafter.abort_call(call)
        assert isinstance(draft(20 + 16), TreeSpec)                     # 16 tokens left: a tree and its extra token
        assert draft(20 + 15) == Chain(RESPONSE[20:34])                 # 15 left: a chain of 14 copied tokens
        assert draft(20 + 5) == Chain(RESPONSE[20:24])
        assert draft(20 + 2) == Chain(RESPONSE[20:21])
        assert draft(20 + 1) is None                                    # one token left: nothing to verify
        # near the limit only intra-task history drafts: nothing to copy, no draft
        assert draft(20 + 5, tuple(range(1, 21)), "another episode") is None
    gru_only = fakes.make_drafter(fakes.tiny_gru(), use_echo=False)
    call = gru_only.begin_call("ep", params(20 + 5), prompt_len=100)
    assert gru_only.propose(call, RESPONSE[:20]) is None


def test_context_limit_and_logprobs_use_chains():
    drafter = fakes.make_drafter(fakes.tiny_gru(), max_model_len=4096)
    fakes.commit(drafter, "ep", RESPONSE)

    def draft(prompt_len, request=None):
        call = drafter.begin_call("ep", request or params(), prompt_len=prompt_len)
        try:
            return drafter.propose(call, RESPONSE[:20])
        finally:
            drafter.abort_call(call)
    assert isinstance(draft(4096 - 20 - 16), TreeSpec)                  # 15 positions fit after the next token
    assert draft(4096 - 20 - 15) == Chain(RESPONSE[20:34])
    assert draft(4096 - 20 - 10) == Chain(RESPONSE[20:29])              # 9 positions left for drafts
    assert draft(4096 - 20 - 1) is None
    assert draft(100, CallParams(max_tokens=2048, stop_ids={STOP}, logprobs=True)) == Chain(RESPONSE[20:35])


def test_gru_only_drafter_ignores_the_history():
    hybrid = fakes.make_drafter(fakes.tiny_gru())
    gru_only = fakes.make_drafter(fakes.tiny_gru(), use_echo=False)
    fresh = fakes.make_drafter(fakes.tiny_gru())            # the same GRU and no history
    for drafter in (hybrid, gru_only):
        fakes.commit(drafter, "ep", RESPONSE)
    for p in (1, 5, 30, 59):
        calls = [d.begin_call("ep", params(), prompt_len=100) for d in (gru_only, fresh, hybrid)]
        assert calls[0].memory is None
        draft = gru_only.propose(calls[0], RESPONSE[:p])
        assert draft == fresh.propose(calls[1], RESPONSE[:p]) and draft.n_valid == 16
        assert hybrid.propose(calls[2], RESPONSE[:p]) != draft          # the hybrid tree also copies the response
        for drafter, call in zip((gru_only, fresh, hybrid), calls):
            drafter.abort_call(call)


# ---- recycled drafts ------------------------------------------------------------------------------------------------
def test_recycled_draft_is_offered_as_chains_until_the_first_difference():
    """The output tokens of a cancelled trial come first, 15 per pass, while the new output equals them."""
    trial = tuple(range(1000, 1040)) + (STOP, 7, 7)                    # 41 tokens to the stop token, then two more
    for drafter in (fakes.make_drafter(fakes.tiny_gru(), resume_memory=False),
                    fakes.make_drafter(resume_memory=False)):
        fakes.commit(drafter, "ep", (5, 6, 7, 8, STOP))
        plain = drafter.begin_call("ep", params(), prompt_len=100)
        call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial)
        assert plain.resume == () and plain.resume_checked == -1
        assert call.resume == trial[:41] and call.resume_checked == 0       # cut at the response boundary
        assert history(call) == history(plain)
        # the output follows the trial: its next 15 tokens, pass after pass, also before the first output token
        assert drafter.propose(call, ()) == Chain(trial[:15])
        assert drafter.propose(call, trial[:1]) == Chain(trial[1:16])
        assert drafter.propose(call, trial[:17]) == Chain(trial[17:32]) and call.resume_checked == 17
        assert drafter.propose(call, trial[:33]) == Chain(trial[33:41])     # the rest, with the stop token
        assert drafter.propose(call, trial[:41]) is None                    # the response has ended
        drafter.abort_call(call)
        # from the first difference on, the request is drafted like one without a recycled draft
        call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial)
        assert drafter.propose(call, trial[:3]) == Chain(trial[3:18])
        output = trial[:5] + (5, 6)
        draft = drafter.propose(call, output)
        assert call.resume_checked == -1 and draft == drafter.propose(plain, output) and isinstance(draft, TreeSpec)
        assert drafter.propose(call, trial[:6]) == drafter.propose(plain, trial[:6])     # and it stays that way
        drafter.abort_call(call)
        # an output shorter than the part already compared is compared from its start
        call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial)
        assert drafter.propose(call, trial[:20]) == Chain(trial[20:35]) and call.resume_checked == 20
        assert drafter.propose(call, output) == drafter.propose(plain, output) and call.resume_checked == -1
        drafter.abort_call(call)
        # a recycled draft that the output outgrows
        call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial[:4])
        assert drafter.propose(call, trial[:2]) == Chain(trial[2:4])
        assert drafter.propose(call, trial[:4] + (5,)) == drafter.propose(plain, trial[:4] + (5,))
        drafter.abort_call(call)
        # near max_tokens the chain leaves room for the extra token; with one token left there is no draft
        call = drafter.begin_call("ep", params(max_tokens=20), prompt_len=100, resume=trial)
        assert call.resume == trial[:20]
        assert drafter.propose(call, trial[:10]) == Chain(trial[10:19])
        assert drafter.propose(call, trial[:19]) is None
        drafter.abort_call(call)
        # the context limit caps the chain too
        call = drafter.begin_call("ep", params(), prompt_len=32768 - 10 - 4, resume=trial)
        assert drafter.propose(call, trial[:10]) == Chain(trial[10:13])
        drafter.abort_call(call)
        # a request that is never drafted takes no recycled draft; negative ids are refused before the request opens
        call = drafter.begin_call("ep", CallParams(max_tokens=2048, stop_ids={STOP}, draftable=False), prompt_len=100,
                                  resume=trial)
        assert call.resume == () and drafter.propose(call, trial[:3]) is None
        drafter.abort_call(call)
        fakes.raises(ValueError, drafter.begin_call, "ep", params(), prompt_len=100, resume=(1, -2))
        # what joins the history is the request's own response
        call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial)
        assert drafter.finish_call(call, trial[:41]) == trial[:41]
        drafter.abort_call(plain)
        assert drafter.store.replies("ep") == ((5, 6, 7, 8, STOP), trial[:41])


def test_recycled_draft_joins_the_history_of_its_own_request_only():
    trial = tuple(range(1000, 1030))                                    # a trial cancelled before its stop token
    earlier = (5, 6, 7, 8, STOP)
    for chain in (True, False):
        drafter = fakes.make_drafter(resume_chain=chain, resume_memory=True)
        fakes.commit(drafter, "ep", earlier)
        call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial)
        assert history(call) == MemoryIndex.from_replies([earlier, trial]).tokens.tolist()
        assert call.resume == (trial if chain else ()) and drafter.store.replies("ep") == (earlier,)
        # after a difference the candidate tree copies the trial's text: 1012 follows 1010, 1011 there
        draft = drafter.propose(call, (9, 9, 1010, 1011))
        assert isinstance(draft, TreeSpec) and draft.tok[1] == 1012 and call.resume_checked == -1
        if chain:                                                       # while the output equals it: chains first
            drafter.abort_call(call)
            call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial)
            assert drafter.propose(call, trial[:3]) == Chain(trial[3:18])
        assert drafter.finish_call(call, trial + (STOP,)) == trial + (STOP,)
        following = drafter.begin_call("ep", params(), prompt_len=100)      # sees the committed responses only
        assert history(following) == MemoryIndex.from_replies([earlier, trial + (STOP,)]).tokens.tolist()
    drafter = fakes.make_drafter(resume_memory=False)                   # chains only
    fakes.commit(drafter, "ep", earlier)
    call = drafter.begin_call("ep", params(), prompt_len=100, resume=trial)
    assert history(call) == MemoryIndex.from_replies([earlier]).tokens.tolist() and call.resume == trial
    drafter = fakes.make_drafter()                                      # both are on unless switched off
    assert drafter.resume_chain and drafter.resume_memory


# ---- several requests per pass --------------------------------------------------------------------------------------
def gru_drafter(gru=True, use_echo=True):
    gru = fakes.tiny_gru(mode="stream", shortlist=SHORTLIST) if gru else None
    return fakes.make_drafter(gru, use_echo=use_echo)


def episode_responses(rng):
    """Three responses that share pieces, so that the later ones can be copied from the earlier ones."""
    pieces = [tuple(rng.randrange(1000, 1600) for _ in range(rng.randrange(8, 30))) for _ in range(10)]
    return [sum((rng.choice(pieces) for _ in range(rng.randrange(4, 9))), ()) + (STOP,) for _ in range(3)]


def two_drafters_with_one_history(rng, gru=True, use_echo=True):
    many, one = gru_drafter(gru, use_echo), gru_drafter(gru, use_echo)
    episodes = {f"ep{e}": episode_responses(rng) for e in range(3)}
    for drafter in (many, one):
        for episode, responses in episodes.items():
            for response in responses[:2]:
                fakes.commit(drafter, episode, response)
    return many, one, episodes


def serve_in_passes(many, one, pairs, targets, rng, check=None):
    """Serve the requests ``pairs[j]`` (the same request opened in both drafters) in passes of changing membership.
    ``many`` drafts a pass with ``propose_many``, ``one`` request by request; the drafts must be equal. Returns the
    kinds of draft each request got: {(j, "TreeSpec" | "Chain" | "NoneType")}."""
    outputs, seen = {j: 1 for j in range(len(pairs))}, set()
    while outputs:
        step = [j for j in outputs if rng.random() < 0.9] or list(outputs)[:1]
        rng.shuffle(step)
        drafts, seconds = many.propose_many([(pairs[j][0], targets[j][:outputs[j]]) for j in step])
        assert isinstance(seconds, float) and seconds > 0 and 0 <= many.last_student_seconds <= seconds
        for j, draft in zip(step, drafts):
            assert draft == one.propose(pairs[j][1], targets[j][:outputs[j]]), (j, outputs[j])
            assert pairs[j][0].resume_checked == pairs[j][1].resume_checked, (j, outputs[j])
            if check is not None:
                check(j, outputs[j], draft)
            seen.add((j, type(draft).__name__))
            outputs[j] += rng.choice((1, 2, 4, 9))
        for j in list(outputs):
            if outputs[j] > len(targets[j]):
                for drafter, call in zip((many, one), pairs[j]):
                    drafter.finish_call(call, targets[j])
                del outputs[j]
    return seen


def test_propose_many_equals_propose():
    rng = random.Random(5)
    for gru, use_echo in ((True, True), (False, True), (True, False)):
        many, one, episodes = two_drafters_with_one_history(rng, gru, use_echo)
        requests = [params(),                                           # trees
                    params(40),                                         # near max_tokens: chains, then nothing
                    params(logprobs=True),                              # chains
                    params(draftable=False),                            # nothing
                    params(string_stop=True),
                    params()]                                           # near the context limit (below): chains
        pairs, targets = [], {}
        for j, request in enumerate(requests):
            episode = f"ep{j % 3}"
            prompt_len = 32768 - 40 if j == 5 else 500
            pairs.append(tuple(d.begin_call(episode, request, prompt_len=prompt_len) for d in (many, one)))
            targets[j] = episodes[episode][2][:-1] + tuple(rng.randrange(1000, 1600) for _ in range(30))
        seen = serve_in_passes(many, one, pairs, targets, rng)
        assert {(0, "TreeSpec"), (1, "TreeSpec"), (1, "NoneType"), (3, "NoneType"), (5, "TreeSpec")} <= seen, seen
        if use_echo:                                                    # chains are copied from intra-task history
            assert {(1, "Chain"), (2, "Chain"), (5, "Chain")} <= seen, seen
        else:
            assert all(kind != "Chain" for _, kind in seen), seen
        if gru:
            assert not many.student._states                             # every request's kept GRU state was dropped


def test_propose_many_offers_recycled_drafts_like_propose():
    rng = random.Random(11)
    many, one, episodes = two_drafters_with_one_history(rng)
    requests = [params(),                                               # recycled chains, then trees
                params(),                                               # the trial equals the whole response
                params(60),                                             # near max_tokens: short chains
                params(),                                               # no recycled draft
                params(draftable=False)]
    pairs, targets, trials = [], {}, {}
    for j, request in enumerate(requests):
        episode = f"ep{j % 3}"
        targets[j] = episodes[episode][2][:-1] + tuple(rng.randrange(1000, 1600) for _ in range(30))
        cut = rng.randrange(10, 40)
        trials[j] = [targets[j][:cut] + tuple(rng.randrange(1000, 1600) for _ in range(25)) + (STOP,),
                     targets[j] + (STOP,), targets[j][:cut] + (STOP,), None, targets[j][:cut]][j]
        pairs.append(tuple(d.begin_call(episode, request, prompt_len=500, resume=trials[j]) for d in (many, one)))
    assert pairs[0][0].resume and pairs[3][0].resume == () and pairs[4][0].resume == ()
    early = []

    def check(j, n, draft):
        if j in (0, 1) and n < 10:                                      # the output is still inside the trial
            assert draft == Chain(trials[j][n:n + 15]), (j, n)
            early.append(j)
    seen = serve_in_passes(many, one, pairs, targets, rng, check)
    assert early and {(0, "Chain"), (0, "TreeSpec"), (1, "Chain"), (2, "Chain"), (3, "TreeSpec"),
                      (4, "NoneType")} <= seen, (early, seen)
    assert not many.student._states


def test_propose_many_rules():
    drafter = gru_drafter()
    call = drafter.begin_call("ep", params(), prompt_len=100)
    fakes.raises(ValueError, drafter.propose_many, [(call, (1001,)), (call, (1001, 1002))])     # one item a request
    drafts, seconds = drafter.propose_many([])
    assert drafts == [] and seconds >= 0
    drafts, _ = drafter.propose_many([(call, (1001, 1002))])
    assert isinstance(drafts[0], TreeSpec) and call.call_id in drafter.student._states
    drafter.abort_call(call)
    assert call.call_id not in drafter.student._states          # a closed request leaves no GRU state behind
    fakes.raises(RuntimeError, drafter.propose_many, [(call, (1001, 1002, 1003))])


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                passed += 1
            except Exception:
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
