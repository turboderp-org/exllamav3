"""
Rewind capability for a recurrent state whose cache mixes position-derived and history-window layers.

DSV4State derives all of DeepSeek-V4's attention state from ``position``, so it advertises in-place
rollback of a whole page (``guaranteed_rollback`` / ``rollback_capacity``) and the generator's
banned-string rewind (Job.receive_sample -> PairedState.rewind_to) takes that branch. DeepSeek-V4.1
shares the same DSA cache with an Engram PLELayerState, whose id/conv window is a destructive shift
register: it can only undo tokens a forward pass recorded as history. Rewinding a settled state
therefore either trips ``PLELayerState.rewind``'s ``num_tokens <= last_history`` (an unexplained
AssertionError escaping the decode loop) or, were that assert relaxed, silently leaves the n-gram
context carrying the token ids the sequence no longer has.

The capability has to come from the layer states sharing the cache, which is what SWATailState does
for the conv tails it composes.

No GPU and no model: the cache is a stub over the real state classes.
"""

import pytest
import torch

from exllamav3.cache.dsa import DSV4State
from exllamav3.cache.recurrent import PairedState
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.ple import PLELayerState

pytestmark = pytest.mark.nogpu


class StubNGramEmbedding:
    context_len = 4
    eos_token_id = 0


class StubPLEModule:
    """DeepSeek-V4.1's Engram layer: no conv, so only the carried token-id context holds state"""
    conv_state_len = 0
    hc_mult = 2
    hidden_size = 4
    ple_embedding = StubNGramEmbedding()


class StubDSALayerState:
    """Stand-in for DSV4LayerState, which rewinds by doing nothing: position-derived by design"""
    def get_checkpoint_size(self):
        return 0

    def rewind(self, slot, last_history, num_tokens):
        pass


class StubCache:
    def __init__(self, layers):
        self._layers = layers

    def get_all_recurrent_layers(self):
        return self._layers


def make_state(with_engram: bool, position: int = 300):
    """A state over the given layer set. ``position`` sits mid-page so a whole-page rollback is
    what the position-derived bookkeeping would offer"""
    layers = {("dsa", 0): StubDSALayerState()}
    ple = None
    if with_engram:
        ple = PLELayerState(StubPLEModule(), max_batch_size = 2, max_history = 4, cache_id = 0)
        ple.alloc(torch.device("cpu"))
        layers[-(position // PAGE_SIZE + 1), 0] = ple
    state = DSV4State(StubCache(layers), slot = 0, position = position, clear = False, test_state = True)
    return state, ple


def test_settled_state_offers_no_in_place_rollback():
    """Settled = no pass recorded history, so nothing can be undone from the Engram window: the
    state must not advertise rollback, and the caller must fall back to a stashed checkpoint"""
    state, _ = make_state(with_engram = True)
    pair = PairedState(target = state)
    target = state.position - 5
    assert state.last_history == 0
    # Mirrors Job.receive_sample's banned-string branch, which rewinds in place wherever every
    # side's rollback capacity allows. On a cache holding an Engram layer state a settled state
    # can undo nothing, so the branch must not be taken -- on the unfixed tree it is, and
    # rewind_to() dies in PLELayerState.rewind's `num_tokens <= last_history`
    if pair.can_rewind_to(target):
        pair.rewind_to(target)
    assert state.position == target + 5
    assert state.rollback_capacity() == 0


def test_recorded_history_still_rewinds_in_place():
    """The other direction matters just as much: the tokens a speculative pass recorded are still
    settled token by token (draft rejection goes through rewind() directly), which must not start
    falling back to a checkpoint restore"""
    state, ple = make_state(with_engram = True)
    # A speculative pass parked four provisional ids right-aligned in the id buffer
    ple.id_state[0] = torch.tensor([0, 1, 2, 3, 10, 11, 12, 13])
    state.position += 4
    state.last_history = 4
    assert PairedState(target = state).can_rewind_to(state.position - 2)
    state.rewind(2)
    assert state.position == 302
    assert state.last_history == 0
    # The window ends at the last kept token: the two settled ids, then the two accepted drafts
    assert ple.id_state[0].tolist()[:ple.ctx] == [2, 3, 10, 11]


def test_position_derived_cache_keeps_page_rollback():
    """V4's cache holds no history-window layer state, so a whole page still rolls back in place"""
    state, _ = make_state(with_engram = False)
    assert state.rollback_capacity() == state.position - state.window_beg
    assert PairedState(target = state).can_rewind_to(state.position - (state.position - state.window_beg))
    state.rewind(state.position - state.window_beg)
    assert state.position == state.window_beg
