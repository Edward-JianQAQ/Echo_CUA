"""Offline components of EchoTree, built from the target model's own trajectories on other tasks.

    python -m echotree.train acceptance   intra-task acceptance rates  -> acceptance-rates.npz
    python -m echotree.train gru          cross-task GRU drafter       -> gru-drafter.pt, shortlist.json
    python -m echotree.train config       drafter configuration that loads these files

Run ``python -m echotree.train --help`` from the repository root. ``echotree.train.trajectories`` describes the input.
"""
