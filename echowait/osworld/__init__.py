"""EchoWait for OSWorld.

``EchoWaitEnv`` puts adaptive visual stabilization into ``DesktopEnv.step``; it works with any
screenshot-only agent and needs no server. The agent adapters add context prefill and speculative
trials for an official agent:

    from echowait.osworld import opencua      # mm_agents.opencua.OpenCUAAgent
    from echowait.osworld import guiowl       # mm_agents.owl_agent.OwlAgent

Each adapter's ``attach(agent, env_hook, client, episode_id)`` returns a ``Session`` for one task
run. ``examples/run_osworld.py`` shows the whole loop.
"""
from echowait.osworld._session import AdapterAbort, Session
from echowait.osworld.env import EchoWaitEnv

__all__ = ["AdapterAbort", "EchoWaitEnv", "Session"]
