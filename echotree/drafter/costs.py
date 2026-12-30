"""Pass costs for the shorter retrieval chain that is drafted near the output or context limit.

The pass-cost table (a JSON file, ``artifacts.pass_costs`` of the drafter configuration) lists, per verification
kernel and query width, the cost of one verification pass at a context of 9000 tokens, plus a small cost per
accepted token. Costs are in units of one ordinary one-token decoding step. Layout::

    {"schema_version": 1, "context_tokens": 9000,
     "rows": [{"kernel": "tree", "query_tokens": 16,
               "cost_ar": <cost of the pass, > 0>, "accepted_token_cost_ar": <cost per accepted token, >= 0>}, ...]}

The chain rule (``kernels.chain_select``) needs two vectors over the draft length d = 0..15: ``base[d]``, the
cost of a pass with 1 query (d = 0) or with the full 16-query width (d >= 1), and ``u[d]``, the extra cost per
expected accepted token. ``u`` is computed as ``lookup(accepted_tokens=1) - base``, in float64.
"""
import hashlib
import json
import math
from pathlib import Path


class CostTable:
    """Pass costs keyed by (kernel, query width): (cost of the pass, cost per accepted token)."""

    def __init__(self, document):
        if document.get("schema_version") != 1:
            raise ValueError("unsupported cost table schema")
        if document.get("context_tokens") != 9000:
            raise ValueError("the cost table must be given for a context of 9000 tokens")
        self.rows = {}
        for row in document["rows"]:
            key = (row["kernel"], row["query_tokens"])
            value, per_accepted = row["cost_ar"], row.get("accepted_token_cost_ar", 0.0)
            if (key in self.rows or type(key[1]) is not int or key[1] < 1
                    or not math.isfinite(value) or value <= 0 or not math.isfinite(per_accepted) or per_accepted < 0):
                raise ValueError("invalid or duplicate cost row")
            self.rows[key] = (float(value), float(per_accepted))

    @classmethod
    def load(cls, path, *, sha256=None):
        """Read the JSON file; with ``sha256``, its bytes must have that SHA-256."""
        raw = Path(path).read_bytes()
        if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError(f"cost table SHA256 mismatch: {path}")
        return cls(json.loads(raw))

    def lookup(self, kernel, query_tokens, accepted_tokens=0):
        """Cost of one pass of kernel ``kernel`` with ``query_tokens`` queries that accepts ``accepted_tokens``."""
        cost, per_accepted = self.rows[(kernel, query_tokens)]
        return cost + accepted_tokens * per_accepted

    def prices(self, kernel="tree", num_draft_tokens=15):
        """(base, u) over draft lengths 0..num_draft_tokens, as Python float lists."""
        width = num_draft_tokens + 1
        base = [self.lookup(kernel, 1 if d == 0 else width) for d in range(width)]
        u = [self.lookup(kernel, 1 if d == 0 else width, 1) - base[d] for d in range(width)]
        return base, u
