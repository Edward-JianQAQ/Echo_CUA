"""The hybrid speculation tree: the intra-task candidate tree merged with the GRU drafter's proposal.

``mix_spec`` builds one tree rooted at the anchor (the last committed token). Nodes are added in four
priority-ordered stages until ``budget`` (15) draft nodes exist; two candidates with the same parent and token
share one node:

1. the first ``echo_prefix_nodes`` (8) nodes of the intra-task candidate tree in BFS (breadth-first) order, i.e.
   the shallowest ones;
2. the GRU drafter's greedy chain, attached from the root (it runs along existing nodes where they agree);
3. the remaining nodes of the intra-task candidate tree, in BFS order, whose parent was kept (a node that no
   longer fits is dropped with its subtree);
4. the GRU drafter's ranked alternative first tokens, as children of the root in rank order.

The result is reordered to BFS by (depth, insertion order). With alternatives the tree always has exactly
``budget`` draft nodes (checked); without an intra-task candidate tree it is the chain plus
``budget - len(chain)`` alternatives that differ from the chain's first token.
"""
from .tree import make_tree_spec


def mix_spec(echo, root, chain, alternatives, *, budget=15, echo_prefix_nodes=8, pad_to=16):
    """The hybrid tree as a ``TreeSpec`` padded to ``pad_to`` rows.

    ``echo``: the intra-task candidate tree (a ``TreeSpec``) or None; ``root``: the anchor token; ``chain`` and
    ``alternatives``: the GRU drafter's chain and ranked first tokens (``StudentDrafter.propose``).
    """
    tokens, parents, depths = [], [], []
    children = {}
    remap = {0: 0}  # node index in the intra-task candidate tree -> node index in the hybrid tree

    def add(parent, token):
        """The child ``token`` of ``parent``: the existing node, a new one, or None once the budget is used."""
        key = (parent, int(token))
        if key in children:
            return children[key]
        if len(tokens) == budget:
            return None
        index = len(tokens) + 1
        children[key] = index
        tokens.append(int(token))
        parents.append(parent)
        depths.append(1 if parent == 0 else depths[parent - 1] + 1)
        return index

    if echo is not None:
        for i in range(1, min(echo.n_valid, echo_prefix_nodes + 1)):
            remap[i] = add(remap[echo.parent[i]], echo.tok[i])
    parent = 0
    for token in chain:
        parent = add(parent, token)
        if parent is None:
            break
    if echo is not None:
        for i in range(1, echo.n_valid):
            if i in remap or echo.parent[i] not in remap:
                continue
            node = add(remap[echo.parent[i]], echo.tok[i])
            if node is not None:
                remap[i] = node
    for token in alternatives:
        if len(tokens) == budget:
            break
        add(0, token)
    spec = make_tree_spec(root, tokens, parents, depths, pad_to=pad_to)
    if alternatives and spec.n_valid != budget + 1:
        raise RuntimeError("root alternatives must fill the tree to the budget")
    return spec
