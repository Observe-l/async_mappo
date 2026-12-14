#!/usr/bin/env python3
"""Start one Scania configuration across five PyTorch seeds."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
NETWORK_SEEDS = (42, 1337, 2024, 3407, 2026)
ENVIRONMENT_SEED = 42
EPISODES = 800
MAX_STEPS = 800
BASE_MAP = ROOT / "onpolicy/envs/rul_schedule/50f.npy"
ALGORITHMS = {
    "ippo": ("ippo", "--simulation_time_discount", "0.9999"),
    "mappo": ("sync", "--simulation_time_discount", "0.9999"),
    "async-mappo": ("async", "--step_discount", "0.99"),
    "event-driven-async-mappo": ("async", "--simulation_time_discount", "0.9999"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=ALGORITHMS)
    parser.add_argument("--broken-hours", type=int, choices=(24, 48, 72), default=48)
    parser.add_argument("--maintenance-hours", type=int, choices=(3, 6, 12), default=6)
    parser.add_argument("--traffic-density", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=130)
    parser.add_argument("--od-csv", type=Path, help="Complete SUMO CSV for the selected nonbaseline density")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.traffic_density <= 0 or not math.isfinite(args.threshold) or args.threshold < 0:
        parser.error("Provide a positive density and a finite, nonnegative threshold")
    if args.traffic_density == 2 and args.od_csv is not None:
        parser.error("Density 2 uses the original 50f.npy")
    od_csv = args.od_csv
    if args.traffic_density != 2:
        od_csv = (od_csv or ROOT / "models/scania_traffic" / f"density_{args.traffic_density}.csv").resolve()
        if not od_csv.is_file():
            parser.error(f"Missing density {args.traffic_density} route table at {od_csv}")

    # Resolve the same runtime dependencies used by the background processes.
    sys.path.insert(0, str(ROOT))
    from onpolicy.envs.scania_schedule.schedule import async_scheduling
    from onpolicy.envs.scania_schedule.trajectories import RUL_DIR
    from train_schedule import get_config, parse_args
    if od_csv is not None:
        try:
            async_scheduling.load_route_times(od_csv)
        except (KeyError, OSError, ValueError) as error:
            parser.error(str(error))
    try:
        playback = json.loads((RUL_DIR / "manifest.json").read_text())
        count = playback["vehicle_count"]
        if count < 1 or any(not (RUL_DIR / f"vehicle_{i}.npz").is_file() for i in range(1, count + 1)):
            parser.error(f"Incomplete Scania playback folder at {RUL_DIR}")
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Scania playback unavailable at {RUL_DIR}. {error}")

    tag = f"broken_{args.broken_hours}h_maintenance_{args.maintenance_hours}h_density_{args.traffic_density}_threshold_{args.threshold:g}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch = ROOT / "results/scania_robustness_800ep" / tag / args.algorithm / f"{socket.gethostname()}_{stamp}"
    baseline, discount, gamma = ALGORITHMS[args.algorithm]
    common = [
        "--algorithm_name", "mappo", "--env_name", "async_schedule",
        "--seed", str(ENVIRONMENT_SEED), "--num_agents", "12",
        "--n_rollout_threads", "1", "--n_training_threads", "1", "--max_steps", str(MAX_STEPS),
        "--num_env_steps", str(EPISODES * MAX_STEPS), "--scania_warmup_rul", "200",
        "--use_recurrent_policy", "--recurrent_N", "6", "--share_policy", "--use_wandb",
        discount, "--gamma", gamma, "--gae_lambda", "0.95", "--schedule_baseline", baseline,
        "--scania_random_empty_dispatch", "--rul_threshold", str(args.threshold),
        "--scania_cmapss_episode_stop", "--scania_cmapss_observation", "--scania_episode_hours", "168",
        "--async_batch_transitions", "9600", "--num_mini_batch", "2", "--unload_reward_coefficient", "5.0",
        "--scania_rul_step_seconds", "600", "--scania_broken_hours", str(args.broken_hours),
        "--scania_maintenance_hours", str(args.maintenance_hours), "--output_root", str(batch),
    ]
    if baseline == "sync":
        common.extend(("--dispatch_interval_seconds", "120"))
    if od_csv is not None:
        common.extend(("--scania_od_measurements", str(od_csv)))

    jobs = {}
    for seed in NETWORK_SEEDS:
        name = f"network_seed_{seed}"
        flags = [*common, "--network_seed", str(seed), "--exp_type", name,
                 "--experiment_name", f"{args.algorithm}_{tag}_{name}",
                 "--latest_checkpoint", str(batch / name / "latest.pt")]
        parse_args([*flags, "--scenario_name", "scania_schedule"], get_config())
        jobs[name] = [sys.executable, "-u", "-m", "onpolicy.envs.scania_schedule", *flags]
    print(batch)
    if args.dry_run:
        for command in jobs.values():
            print(shlex.join(command))
        return

    batch.mkdir(parents=True, exist_ok=False)
    route_file = od_csv or BASE_MAP
    manifest = {
        "algorithm": args.algorithm, "episodes": EPISODES, "network_seeds": NETWORK_SEEDS,
        "environment_seed": ENVIRONMENT_SEED, "broken_hours": args.broken_hours,
        "maintenance_hours": args.maintenance_hours, "traffic_density": args.traffic_density,
        "threshold": args.threshold, "route_file": str(route_file),
        "route_sha256": hashlib.sha256(route_file.read_bytes()).hexdigest(), "commands": jobs,
    }
    (batch / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Write the actual exit status beside the training log even after the launcher exits.
    wrapper = 'status_file=$1; shift; "$@"; status=$?; printf "%s\\n" "$status" > "$status_file"; exit "$status"'
    environment = {**os.environ, "WANDB_MODE": "disabled",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for name, command in jobs.items():
        folder = batch / name
        folder.mkdir()
        (folder / "command.txt").write_text(shlex.join(command) + "\n")
        with (folder / "training.log").open("wb") as log:
            process = subprocess.Popen(
                ["bash", "-c", wrapper, "scania-seed", str(folder / "exit_code"), *command],
                cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        (folder / "train.pid").write_text(f"{process.pid}\n")
        print(f"{name} PID {process.pid}")


if __name__ == "__main__":
    main()
