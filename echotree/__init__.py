"""EchoTree: the lossless speculative decoder of EchoCUA.

At each decoding step EchoTree drafts candidate tokens from the intra-task history (the earlier responses of the
same task run) and from cross-task history (a small GRU drafter), merges them into one hybrid speculation tree
and has the target model verify the tree in a single forward pass. EchoTree is lossless: the target model
accepts a draft token only if it matches its own output.

    echotree.drafter   builds the draft of every verification pass (CPU retrieval and the GRU drafter)
    echotree.vllm      tree verification inside vLLM 0.19 (attention, tree walk, KV compaction, drafter hooks)
    echotree.server    the OpenAI-compatible server
    echotree.train     builds the acceptance table and trains the GRU drafter from a model's own trajectories
"""
