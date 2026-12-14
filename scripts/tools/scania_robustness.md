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

The Async-MAPPO baseline uses step discount with gamma 0.99. Event-Driven
Async-MAPPO, IPPO and MAPPO retain the comparison runs' time discount with gamma
0.9999. Synchronous MAPPO uses a 120-second dispatch interval.

Density 2 uses the original `onpolicy/envs/rul_schedule/50f.npy`. For additional
densities, either place a complete route table at
`models/scania_traffic/density_<level>.csv` or pass its path with `--od-csv`.
The table must contain one measured, positive driving time for each of the
2,450 cross-factory routes. It uses the SUMO export columns `od`,
`driving_time_s`, and `status`. Route distances and same-factory entries come
from the original map.

Find logs, checkpoints and the batch manifest under
`results/scania_robustness_800ep/<configuration>/<algorithm>/<host>_<timestamp>/`.
Each seed has its own folder with `training.log`, `command.txt`, `train.pid`,
`exit_code` after exit, and a resumable `latest.pt` after the first episode.
