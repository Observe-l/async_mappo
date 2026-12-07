"""Use Scania RUL with the shared factory simulation and MAPPO observations."""

import json

import numpy as np

from onpolicy.envs.rul_schedule.schedule import async_scheduling as BaseSchedule
from .trajectories import RUL_DIR, TICKS_PER_TIME_STEP
from .truck import Truck


class async_scheduling(BaseSchedule):
    episode_tick_limit = 168 * 3600

    def __init__(self, args):
        self.position_only = getattr(args, "scania_position_only", False)
        if getattr(args, "scania_cmapss_episode_stop", False):
            self.episode_tick_limit = BaseSchedule.episode_tick_limit
        manifest = json.loads((RUL_DIR / "manifest.json").read_text())
        if manifest["ticks_per_time_step"] != TICKS_PER_TIME_STEP:
            raise ValueError("Scania RUL playback does not match the simulation clock")
        self.vehicle_count = manifest["vehicle_count"]
        self.initial_rul = getattr(args, "scania_warmup_rul", 200.0)
        self.random_empty_dispatch = getattr(args, "scania_random_empty_dispatch", False)
        if self.vehicle_count < 1:
            raise ValueError("Scania playback requires at least one test vehicle")
        self.apply_recovery_reward_override = not args.use_rul_agent
        super().__init__(args)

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

    def _make_truck(self, truck_id, map_data):
        return Truck(truck_id, map_data, RUL_DIR, self.vehicle_count, self.initial_rul,
                     random_empty_dispatch=self.random_empty_dispatch)

    def _get_reward(self):
        if self.use_rul_agent:
            return super()._get_reward()

        # Charge the existing breakdown penalty when repair begins, even if
        # the truck cannot return to service before the episode ends.
        failed = [truck for truck in self.truck_agents if truck.broken_flag and truck.recover_flag == 2]
        rewards = super()._get_reward()
        for truck in failed:
            agent_id = int(truck.id.split("_")[1])
            rewards[agent_id, 0] -= 50
            truck.cumulate_reward -= 50
            truck.recover_flag = 0
        return rewards
