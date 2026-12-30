"""EchoTree's OpenAI-compatible server (HTTP over a Unix socket and/or TCP).

``python -m echotree.server --help``. Importing this package does not import torch or vLLM.
``echotree.server.app`` is the HTTP front-end (chat completions and the speculative-trial protocol);
``echotree.server.engine`` is the thread that owns the vLLM engine behind it.
"""
