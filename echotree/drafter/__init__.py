"""EchoTree drafter: builds the draft of each verification pass (CPU retrieval plus the GRU drafter).

``Drafter`` keeps the intra-task history of every episode (one task run) and returns, per decoding step, a hybrid
speculation tree (``TreeSpec``), a shorter chain draft (``Chain``) or nothing. Modules:

    drafter   the per-request lifecycle and the per-step draft
    memory    the intra-task history: the stored responses per episode and the per-call retrieval index
    echo      drafting from intra-task history: candidate pool, candidate tree, retrieval chain
    kernels   the numba kernels behind ``echo``
    bins      the bins of the acceptance table
    prior     the acceptance table (acceptance rates per bin)
    costs     the pass costs that size the shorter chain draft
    student   the GRU drafter (drafting from cross-task history)
    mix       the hybrid speculation tree
    tree      the draft containers ``TreeSpec`` and ``Chain``
    request   per-request parameters and the boundary of a response
    config    the drafter configuration
"""
from .config import DrafterConfig, load_config
from .drafter import Call, Drafter
from .memory import EpisodeStore, MemoryIndex
from .request import CallParams, bounded_reply
from .tree import Chain, TreeSpec, make_tree_spec

__all__ = ["Call", "CallParams", "Chain", "Drafter", "DrafterConfig", "EpisodeStore", "MemoryIndex",
           "TreeSpec", "bounded_reply", "load_config", "make_tree_spec"]
