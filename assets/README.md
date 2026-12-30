# Trained files

EchoTree loads four files per target model. They are listed, with their SHA-256, in `configs/drafter-<model>.yaml`,
and every file is checked against its checksum when the server starts.

| File | What it is |
|---|---|
| `<model>/acceptance-rates.npz` | Intra-task acceptance rates: how many candidate nodes were accepted and rejected, by tree depth, match length and further match features. EchoTree uses the smoothed rates to keep the 15 candidate tokens most likely to be accepted. |
| `<model>/gru-drafter.safetensors` | The cross-task GRU drafter: a two-layer GRU with hidden size 512 over the target model's vocabulary, with tied input and output embeddings and an output bias (81.2M parameters). Downloaded with `python scripts/download_weights.py`. |
| `<model>/shortlist.json` | The token ids of the GRU drafter's output layer. |
| `pass-costs.json` | The relative cost of a verification pass, used to choose the draft length near the output or context limit. Shared by all models. |

The acceptance rates and the GRU drafter of each model are built offline from the model's own trajectories on
OSWorld tasks that are disjoint from the OSWorld-100 evaluation tasks (`examples/osworld-100.json`): 261 tasks
for the acceptance rates, of which 221 train the GRU drafter and 40 validate it.

To build these files for another model from its own trajectories, see "Using your own model" in the top-level
README.
