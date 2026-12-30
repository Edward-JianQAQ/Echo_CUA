"""Draft containers: ``TreeSpec`` (a speculation tree in BFS, i.e. breadth-first, order) and ``Chain``.

A draft carries no step id; the vLLM integration attaches one when it stages a tree for a verification pass.

Node 0 is the root (the anchor: the last committed token). Node i > 0 has a parent < i, a depth (its rotary
position offset from the root) and an ancestor bitmask ``anc[i] = anc[parent] | 1 << i`` (its row of the
attention mask: a node sees its ancestors and itself). Nodes ``n_valid..len-1`` are padding dummies that never
match.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Chain:
    """A plain list of draft tokens, verified by vLLM's own sampler (or, with several requests per pass, walked
    as a one-path tree)."""
    tokens: tuple


@dataclass(frozen=True)
class TreeSpec:
    """A speculation tree; ``__post_init__`` checks the root, the parent order, the depths, the ancestor masks,
    the uniqueness of real children and that dummies never match."""
    tok: tuple       # model input token per node (dummies use the dummy token)
    parent: tuple    # parent index, -1 for the root
    depth: tuple     # depth below the root
    acc_tok: tuple   # token a node accepts in the walk; -1 for dummies
    anc: tuple       # ancestor bitmask including the node itself
    n_valid: int     # number of real rows (the root + the real nodes); they come first

    def __post_init__(self):
        n = len(self.tok)
        if not 1 <= self.n_valid <= n <= 64:
            raise ValueError("TreeSpec requires 1 <= n_valid <= N <= 64")
        if any(len(getattr(self, name)) != n for name in ("parent", "depth", "acc_tok", "anc")):
            raise ValueError("TreeSpec arrays must have the same size")
        if self.parent[0] != -1 or self.depth[0] != 0 or self.anc[0] != 1:
            raise ValueError("invalid root")
        if any(t < 0 for t in self.tok):
            raise ValueError("model input token IDs must be nonnegative")
        seen = set()
        for i in range(1, n):
            p = self.parent[i]
            if not 0 <= p < i:
                raise ValueError("parent must precede its child")
            if self.depth[i] != self.depth[p] + 1:
                raise ValueError("depth must follow parent")
            if self.anc[i] != self.anc[p] | (1 << i):
                raise ValueError("ancestor row must contain exactly ancestors and self")
            if i < self.n_valid:
                key = (p, self.acc_tok[i])
                if self.acc_tok[i] != self.tok[i] or key in seen:
                    raise ValueError("valid trie children must be unique and match input token")
                seen.add(key)
            elif self.acc_tok[i] != -1:
                raise ValueError("dummy nodes must never match")

    def _child(self, node, token):
        """The real child of ``node`` that accepts ``token``, or None."""
        return next((i for i in range(1, self.n_valid)
                     if self.parent[i] == node and self.acc_tok[i] == token), None)

    def walk(self, top1, *, eos_ids=(), max_emitted=None):
        """Greedy acceptance (CPU reference of the GPU walk): emitted tokens and node path.

        ``top1[i]`` is the target's argmax after node i. Starting at the root, emit top1 of the current node and
        move to the child that accepts it; stop when there is none. The emitted tokens are the accepted children
        plus one bonus token. ``eos_ids`` and ``max_emitted`` optionally end the walk right after an accepted
        token (a token in ``eos_ids``, or the ``max_emitted``-th emitted token); the GPU walk has no such stop.
        """
        if len(top1) != len(self.tok):
            raise ValueError("one top-1 token is required per query row")
        if max_emitted is not None and (type(max_emitted) is not int or max_emitted < 1):
            raise ValueError("max_emitted must be a positive integer")
        cur, emitted, path = 0, [], [0]
        while True:
            want = int(top1[cur])
            if want < 0:
                raise ValueError("top-1 token IDs must be nonnegative")
            emitted.append(want)
            child = self._child(cur, want)
            if child is None:
                return tuple(emitted), tuple(path)
            path.append(child)
            cur = child
            if want in eos_ids or (max_emitted is not None and len(emitted) >= max_emitted):
                return tuple(emitted), tuple(path)

    def accept(self, continuation):
        """Node path accepted when the target's next tokens are ``continuation``: the longest path from the root
        whose tokens are a prefix of it."""
        cur, path = 0, [0]
        for want in continuation:
            child = self._child(cur, int(want))
            if child is None:
                break
            path.append(child)
            cur = child
        return tuple(path)

    def path_tokens(self, node):
        """Tokens from the root (exclusive) down to ``node``."""
        values = []
        while node:
            values.append(self.tok[node])
            node = self.parent[node]
        return tuple(reversed(values))


def make_tree_spec(root, tokens, parents, depths, *, pad_to=16, dummy_token=0):
    """Reorder a selected tree into BFS order (depth, then selection order) and pad it.

    ``parents`` address the root as 0 and the selected nodes as 1..n in selection order. The padding rows up to
    ``pad_to`` are dummy children of the root: ``dummy_token`` as model input, ``acc_tok`` = -1.
    """
    if len(tokens) != len(parents) or len(tokens) != len(depths):
        raise ValueError("selected tree arrays differ in size")
    n = len(tokens)
    if pad_to < n + 1 or pad_to > 64:
        raise ValueError("invalid padded query size")
    order = sorted(range(n), key=lambda i: (int(depths[i]), i))
    remap = {0: 0, **{src + 1: new + 1 for new, src in enumerate(order)}}
    tok, par, dep, acc, anc = [int(root)], [-1], [0], [int(root)], [1]
    for src in order:
        p = remap[int(parents[src])]
        tok.append(int(tokens[src]))
        acc.append(int(tokens[src]))
        par.append(p)
        dep.append(int(depths[src]))
        anc.append(anc[p] | (1 << (len(tok) - 1)))
    n_valid = len(tok)
    while len(tok) < pad_to:
        i = len(tok)
        tok.append(int(dummy_token))
        par.append(0)
        dep.append(1)
        acc.append(-1)
        anc.append(1 | (1 << i))
    return TreeSpec(tuple(tok), tuple(par), tuple(dep), tuple(acc), tuple(anc), n_valid)
