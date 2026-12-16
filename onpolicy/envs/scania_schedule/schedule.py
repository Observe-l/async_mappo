"""Use Scania RUL with the shared factory simulation and MAPPO observations."""

import csv
import json
from pathlib import Path

import numpy as np

from onpolicy.envs.rul_schedule.schedule import async_scheduling as BaseSchedule
from .trajectories import RUL_DIR, TICKS_PER_TIME_STEP
from .truck import Truck


class async_scheduling(BaseSchedule):
    episode_tick_limit = 168 * 3600

    def __init__(self, args):
        self.dispatch_interval = (args.dispatch_interval_seconds
                                  if getattr(args, "schedule_baseline", None) == "sync" else None)
        self.position_only = getattr(args, "scania_position_only", False)
        self.discount_exclude_downtime = getattr(args, "scania_discount_exclude_downtime", False)
        episode_hours = getattr(args, "scania_episode_hours", None)
        if episode_hours is not None:
            self.episode_tick_limit = episode_hours * 3600
        elif getattr(args, "scania_cmapss_episode_stop", False):
            self.episode_tick_limit = BaseSchedule.episode_tick_limit
        manifest = json.loads((RUL_DIR / "manifest.json").read_text())
        if manifest["ticks_per_time_step"] != TICKS_PER_TIME_STEP:
            raise ValueError("Scania RUL playback does not match the simulation clock")
        self.vehicle_count = manifest["vehicle_count"]
        self.rul_step_seconds = getattr(args, "scania_rul_step_seconds", None) or TICKS_PER_TIME_STEP
        self.initial_rul = getattr(args, "scania_warmup_rul", 200.0)
        self.random_empty_dispatch = getattr(args, "scania_random_empty_dispatch", False)
        self.maintain_time = getattr(args, "scania_maintenance_hours", 6) * 3600
        self.broken_time = getattr(args, "scania_broken_hours", 48) * 3600
        self.route_times = None
        route_file = getattr(args, "scania_od_measurements", None)
        if route_file is not None:
            self.route_times = self.load_route_times(route_file)
        if self.vehicle_count < 1:
            raise ValueError("Scania playback requires at least one test vehicle")
        self.apply_recovery_reward_override = not args.use_rul_agent
        super().__init__(args)

    def step(self, action_dict):
        if self.dispatch_interval is not None:
            return self._step_synchronous(action_dict)
        if not self.discount_exclude_downtime:
            return super().step(action_dict)
        downtime_before = [truck.downtime_seconds for truck in self.truck_agents]
        obs, rewards, done, info = super().step(action_dict)
        info["discount_seconds"] = [
            info["step_length"] - (truck.downtime_seconds - before)
            for truck, before in zip(self.truck_agents, downtime_before)
        ]
        return obs, rewards, done, info

    def _step_synchronous(self, action_dict):
        self._set_action(action_dict)
        self.record_debug(self.episode_len, action_dict)
        held = set()
        ticks = min(self.dispatch_interval, self.episode_tick_limit - self.episode_len)
        rewards = np.zeros((self.truck_num, 1))
        for _ in range(ticks):
            self.producer.produce_step(held)
            self.episode_len += 1
            ready = set()
            for truck in self.truck_agents:
                if truck in held or not truck.operable_flag:
                    continue
                if self.use_rul_agent and truck.rul < self.rul_threshold:
                    truck.maintain()
                    self.record_debug(self.episode_len, {int(truck.id.split('_')[1]): self.factory_num})
                else:
                    ready.add(truck)
            if ready:
                rewards += self._get_reward(ready)
                held.update(ready)

        obs = self._get_obs()
        self.flag_reset()
        self.save_results(self.episode_len, ticks, action_dict, rewards)
        self.done[:] = self.episode_len >= self.episode_tick_limit
        return obs, rewards, self.done.copy(), {"step_length": ticks}

    def _get_obs(self):
        if not self.position_only:
            return super()._get_obs()
        return {
            int(truck.id.split("_")[1]): np.array([int(truck.position[7:])], dtype=np.float32)
            for truck in self.truck_agents
            if truck.operable_flag
        }

    def _update_rul(self, truck):
        # The truck's clock updates its cached RUL as each readout becomes available.
        pass

    @staticmethod
    def load_route_times(path):
        base = np.load(Path(__file__).resolve().parents[1] / "rul_schedule" / "50f.npy",
                       allow_pickle=True).item()["time"]
        expected = {route for route in base if len(set(route.split("_to_"))) == 2}
        times = {}
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                route = row["od"]
                if route in times or route not in expected or row["status"] not in {"measured", "estimated"}:
                    raise ValueError(f"{path}: invalid, duplicate or missing route {route}")
                seconds = float(row["driving_time_s"])
                if not np.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"{path}: invalid driving time for {route}")
                times[route] = seconds
        if times.keys() != expected:
            raise ValueError(f"{path}: missing {len(expected - times.keys())} routes")
        return times

    def _load_map_data(self):
        data = super()._load_map_data()
        if self.route_times is not None:
            data["time"].update(self.route_times)
        return data

    def _make_truck(self, truck_id, map_data):
        return Truck(truck_id, map_data, RUL_DIR, self.vehicle_count, self.initial_rul,
                     random_empty_dispatch=self.random_empty_dispatch, rul_step_seconds=self.rul_step_seconds,
                     maintain_time=self.maintain_time, broken_time=self.broken_time)

    def _get_reward(self, eligible=None):
        if self.use_rul_agent:
            return super()._get_reward(eligible)

        # Charge the existing breakdown penalty when repair begins, even if
        # the truck cannot return to service before the episode ends.
        failed = [truck for truck in self.truck_agents if truck.broken_flag and truck.recover_flag == 2]
        rewards = super()._get_reward(eligible)
        for truck in failed:
            agent_id = int(truck.id.split("_")[1])
            rewards[agent_id, 0] -= 50
            truck.cumulate_reward -= 50
            truck.recover_flag = 0
        return rewards
