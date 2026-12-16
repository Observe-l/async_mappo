# Scania robustness experiments

Use the repository's training Python environment. On each computer, provide
`models/scania_rul_playback/manifest.json` and all numbered `vehicle_*.npz` files
from the same playback export. GPU selection follows `CUDA_VISIBLE_DEVICES`.

Each call starts one configuration for 800 episodes and launches five background
jobs. The PyTorch seeds are 42, 1337, 2024, 3407 and 2026. The Python and NumPy
environment seed is fixed at 42. Different policy decisions can lead to different
event and random-draw sequences even with the same initial environment seed.

```bash
python scripts/tools/launch_scania_robustness.py event-driven-async-mappo \
  --broken-hours 24 --maintenance-hours 6 --traffic-density 2 --threshold 130
```

The algorithm names are `ippo`, `mappo`, `async-mappo`, and
`event-driven-async-mappo`. Accepted breakdown durations are 24, 48 and 72 hours.
Accepted maintenance durations are 3, 6 and 12 hours. Defaults are 48 hours,
6 hours, traffic density 2, and RUL threshold 130. Add `--dry-run` to inspect
and validate the five commands before starting. The full 3 × 3 factorial at one
density and threshold comprises 36 configurations and 180 training jobs.

To let the policy choose when to perform maintenance, pass
`--learn-maintenance` in place of `--threshold`:

```bash
python scripts/tools/launch_scania_robustness.py event-driven-async-mappo \
  --broken-hours 48 --maintenance-hours 6 --traffic-density 2 --learn-maintenance
```

The observation still includes predicted RUL. The action space has 51 choices:
the 50 factory destinations and maintenance (action index 50). The mode uses
the environment's existing learned-maintenance rewards and stores results under
a separate `learned_maintenance` configuration.

The Async-MAPPO baseline uses step discount with gamma 0.99. Event-Driven
Async-MAPPO, IPPO and MAPPO retain the comparison runs' time discount with gamma
0.9999. Synchronous MAPPO uses a 120-second dispatch interval.

The launcher selects the table automatically from `--traffic-density`. Density
2 uses the original `onpolicy/envs/rul_schedule/50f.npy`. Densities 4, 6, 8
and 12 use `onpolicy/envs/scania_schedule/traffic/density_<level>.csv`.
Include those files when syncing the repository to another computer.
Density 12 includes 2,442 measured routes and eight estimates equal to the
corresponding times from `50f.npy` multiplied by 3.91.
To supply another complete route table, pass its path with `--od-csv` or
place it at `models/scania_traffic/density_<level>.csv` for a density without
a bundled table.
The table must contain one positive driving time for each of the
2,450 cross-factory routes. It uses the SUMO export columns `od`,
`driving_time_s`, and `status` (`measured` or `estimated`). Route distances and same-factory entries come
from the original map.

Find logs, checkpoints and the batch manifest under
`results/scania_robustness_800ep/<configuration>/<algorithm>/<host>_<timestamp>/`.
Each seed has its own folder with `training.log`, `command.txt`, `train.pid`,
`exit_code` after exit, and a resumable `latest.pt` after the first episode.

To recover interrupted seeds, rerun the same launch command on the same
computer. The launcher selects the latest matching batch for that host and
skips seeds that are still running or exited successfully. Interrupted seeds
continue from `latest.pt` when present, or start at episode 0 if they never
saved a checkpoint. Logs and command history are appended in the original seed
folder. Use `--dry-run` to preview which jobs would be submitted or
`--batch-dir PATH` to select an older matching batch.

The launcher disables per-truck episode debug CSVs for new and resumed
training. To remove existing `debug` folders from seeds with `exit_code` set
to 0, run `python scripts/tools/clean_scania_robustness.py`. Add `--dry-run`
to preview the cleanup.
