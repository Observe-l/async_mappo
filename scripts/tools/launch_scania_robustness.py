#!/usr/bin/env python3
"""Start or resume a Scania configuration across five PyTorch seeds."""
import argparse
from datetime import datetime, timezone
import fcntl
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
TRAFFIC_TABLES = ROOT / "onpolicy/envs/scania_schedule/traffic"
ALGORITHMS = {
    "ippo": ("ippo", "--simulation_time_discount", "0.9999"),
    "mappo": ("sync", "--simulation_time_discount", "0.9999"),
    "async-mappo": ("async", "--step_discount", "0.99"),
    "event-driven-async-mappo": ("async", "--simulation_time_discount", "0.9999"),
}


def seed_status(folder, processes, experiment_name):
    pid_file = folder / "train.pid"
    if pid_file.is_file():
        pid = pid_file.read_text().strip()
        for line in processes:
            fields = line.split(None, 2)
            if len(fields) == 3 and fields[0] == pid and not fields[1].startswith("Z"):
                if str(folder / "exit_code") in fields[2] or experiment_name + "@" in fields[2]:
                    return "running"
    exit_file = folder / "exit_code"
    if exit_file.is_file() and exit_file.read_text().strip() == "0":
        return "completed"
    return "resume" if (folder / "latest.pt").is_file() else "start"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=ALGORITHMS)
    parser.add_argument("--broken-hours", type=int, choices=(24, 48, 72), default=48)
    parser.add_argument("--maintenance-hours", type=int, choices=(3, 6, 12), default=6)
    parser.add_argument("--traffic-density", type=int, default=2)
    maintenance = parser.add_mutually_exclusive_group()
    maintenance.add_argument("--threshold", type=float, help="Automatic maintenance threshold (default: 130)")
    maintenance.add_argument("--learn-maintenance", action="store_true",
                             help="Let the policy choose maintenance as action 50")
    parser.add_argument("--od-csv", type=Path, help="Complete SUMO CSV for the selected nonbaseline density")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-dir", type=Path,
                        help="Select a specific existing batch instead of the latest batch on this host")
    args = parser.parse_args()
    threshold = None if args.learn_maintenance else (130 if args.threshold is None else args.threshold)
    if args.traffic_density <= 0 or (threshold is not None and
                                    (not math.isfinite(threshold) or threshold < 0)):
        parser.error("Provide a positive density and a finite, nonnegative threshold")
    if args.traffic_density == 2 and args.od_csv is not None:
        parser.error("Density 2 uses the original 50f.npy")
    od_csv = args.od_csv
    if args.traffic_density != 2:
        filename = f"density_{args.traffic_density}.csv"
        packaged = TRAFFIC_TABLES / filename
        if od_csv is None:
            od_csv = packaged if packaged.is_file() else ROOT / "models/scania_traffic" / filename
        od_csv = od_csv.resolve()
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

    maintenance_tag = "learned_maintenance" if args.learn_maintenance else f"threshold_{threshold:g}"
    tag = (f"broken_{args.broken_hours}h_maintenance_{args.maintenance_hours}h_"
           f"density_{args.traffic_density}_{maintenance_tag}")
    parent = ROOT / "results/scania_robustness_800ep" / tag / args.algorithm
    # Serialize selection and process creation for simultaneous launcher invocations.
    if not args.dry_run:
        parent.mkdir(parents=True, exist_ok=True)
        launch_lock = (parent / ".launch.lock").open("a")
        fcntl.flock(launch_lock, fcntl.LOCK_EX)
    host = socket.gethostname()
    candidates = sorted(p.parent for p in parent.glob(f"{host}_*/manifest.json"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    batch = args.batch_dir.resolve() if args.batch_dir else (
        candidates[-1] if candidates else parent / f"{host}_{stamp}")
    baseline, discount, gamma = ALGORITHMS[args.algorithm]
    common = [
        "--algorithm_name", "mappo", "--env_name", "async_schedule",
        "--seed", str(ENVIRONMENT_SEED), "--num_agents", "12",
        "--n_rollout_threads", "1", "--n_training_threads", "1", "--max_steps", str(MAX_STEPS),
        "--num_env_steps", str(EPISODES * MAX_STEPS), "--scania_warmup_rul", "200",
        "--use_recurrent_policy", "--recurrent_N", "6", "--share_policy", "--use_wandb",
        discount, "--gamma", gamma, "--gae_lambda", "0.95", "--schedule_baseline", baseline,
        "--scania_random_empty_dispatch", "--no_episode_debug",
        "--scania_cmapss_episode_stop", "--scania_cmapss_observation", "--scania_episode_hours", "168",
        "--async_batch_transitions", "9600", "--num_mini_batch", "2", "--unload_reward_coefficient", "5.0",
        "--scania_rul_step_seconds", "600", "--scania_broken_hours", str(args.broken_hours),
        "--scania_maintenance_hours", str(args.maintenance_hours), "--output_root", str(batch),
    ]
    if args.learn_maintenance:
        common.append("--learn_maintenance")
    else:
        common.extend(("--rul_threshold", str(threshold)))
    if baseline == "sync":
        common.extend(("--dispatch_interval_seconds", "120"))
    manifest_file = batch / "manifest.json"
    route_file = od_csv or BASE_MAP
    manifest = {
        "algorithm": args.algorithm, "episodes": EPISODES, "network_seeds": list(NETWORK_SEEDS),
        "environment_seed": ENVIRONMENT_SEED, "broken_hours": args.broken_hours,
        "maintenance_hours": args.maintenance_hours, "traffic_density": args.traffic_density,
        "maintenance_mode": "learned" if args.learn_maintenance else "threshold",
        "threshold": threshold, "route_file": str(route_file),
        "route_sha256": hashlib.sha256(route_file.read_bytes()).hexdigest(),
    }
    existing = manifest_file.is_file()
    if args.batch_dir and (not existing or batch.parent != parent):
        parser.error("--batch-dir must be an existing batch for this configuration in results")
    if existing:
        saved = json.loads(manifest_file.read_text())
        saved.setdefault("maintenance_mode", "threshold")
        for key, value in manifest.items():
            if key != "route_file" and saved.get(key) != value:
                parser.error(f"{batch}: existing batch differs in {key}")
        if od_csv is not None and args.od_csv is None:
            previous = Path(saved["route_file"])
            if previous.is_file() and hashlib.sha256(previous.read_bytes()).hexdigest() == manifest["route_sha256"]:
                od_csv = previous
    if od_csv is not None:
        common.extend(("--scania_od_measurements", str(od_csv)))
    processes = subprocess.check_output(["ps", "-eo", "pgid=,stat=,args="], text=True).splitlines()
    jobs = {}
    for seed in NETWORK_SEEDS:
        name = f"network_seed_{seed}"
        experiment_name = f"{args.algorithm}_{tag}_{name}"
        folder = batch / name
        status = seed_status(folder, processes, experiment_name)
        if status in ("running", "completed"):
            print(f"{name}: {status}, skipping")
            continue
        flags = [*common, "--network_seed", str(seed), "--exp_type", name,
                 "--experiment_name", experiment_name, "--latest_checkpoint", str(folder / "latest.pt")]
        if status == "resume":
            flags.extend(("--resume_checkpoint", str(folder / "latest.pt")))
        parse_args([*flags, "--scenario_name", "scania_schedule"], get_config())
        jobs[name] = [sys.executable, "-u", "-m", "onpolicy.envs.scania_schedule", *flags]
    print(batch)
    if args.dry_run:
        for command in jobs.values():
            print(shlex.join(command))
        return

    if not existing:
        batch.mkdir(parents=True, exist_ok=False)
        manifest_file.write_text(json.dumps(dict(manifest, commands=jobs), indent=2) + "\n")
    # Write the actual exit status beside the training log even after the launcher exits.
    wrapper = 'status_file=$1; shift; "$@"; status=$?; printf "%s\\n" "$status" > "$status_file"; exit "$status"'
    environment = {**os.environ, "WANDB_MODE": "disabled",
                   "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for name, command in jobs.items():
        folder = batch / name
        folder.mkdir(exist_ok=True)
        exit_file = folder / "exit_code"
        exit_file.unlink(missing_ok=True)
        with (folder / "command.txt").open("a") as history:
            history.write(shlex.join(command) + "\n")
        with (folder / "training.log").open("ab") as log:
            process = subprocess.Popen(
                ["bash", "-c", wrapper, "scania-seed", str(folder / "exit_code"), *command],
                cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        (folder / "train.pid").write_text(f"{process.pid}\n")
        print(f"{name} PID {process.pid}")


if __name__ == "__main__":
    main()
