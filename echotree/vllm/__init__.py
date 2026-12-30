"""EchoTree on vLLM 0.19: tree verification inside the GPU worker (attention, walk, KV compaction, drafter hooks).

The modules need vLLM and Triton; ``echotree.vllm.worker.EchoTreeWorker`` is the ``worker_cls`` of the engine.

    engine      engine arguments and process environment
    worker      the worker class and its RPCs
    proposer    EchoTree as vLLM's draft proposer: the request lifecycle and the per-step draft
    runner      tree verification inside the model runner
    attention   the split-KV ancestor attention backend
    kernels     the Triton kernels: ancestor attention, tree walk, KV compaction
    tree        CPU-side tree bookkeeping of one verification pass
    sampling    the sampled tree walk (T > 0)
    batch       several requests per pass (``max_num_seqs > 1``)
"""
