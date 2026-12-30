"""EchoWait: the agent-loop side of EchoCUA.

Between two model calls of a computer-use agent, EchoWait

* replaces the fixed delay after an action with **adaptive visual stabilization**, which releases
  the next screenshot as soon as the screen settles (``Stabilizer``), and
* keeps the model server busy during the wait that remains (``EarlyInference``): it **prefills**
  the prompt prefix that every later request shares, starts a **speculative trial** on each
  captured screenshot and keeps that trial if the same screenshot is released. A trial that is
  not kept is cancelled, and the serving engine recycles its tokens as EchoTree drafts for the
  restarted request.

The mechanisms work separately: the stabilizer needs no server, and prefill and trials can each
be switched off. ``echowait.osworld`` connects them to OSWorld's ``DesktopEnv`` and to the
official OpenCUA and GUI-Owl agents.
"""
from echowait.client import ChatReply, PolicyClient
from echowait.early_inference import (EPISODE_HEADER, SPECULATIVE_HEADER, EarlyInference, new_episode_id,
                                      prefill_body)
from echowait.stabilizer import DESKTOP, Frame, Stabilizer, StabilizerConfig, changed_pixels, decode_screenshot

__all__ = [
    "DESKTOP", "EPISODE_HEADER", "SPECULATIVE_HEADER", "ChatReply", "EarlyInference", "Frame", "PolicyClient",
    "Stabilizer", "StabilizerConfig", "changed_pixels", "decode_screenshot", "new_episode_id", "prefill_body",
]
