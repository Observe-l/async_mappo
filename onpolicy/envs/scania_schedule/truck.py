"""Advance a Scania trajectory on the truck's cumulative driving clock."""

import random

import numpy as np

from onpolicy.envs.rul_schedule.truck import Truck as ScheduleTruck
from .trajectories import TICKS_PER_TIME_STEP


class Truck(ScheduleTruck):
    def __init__(self, truck_id, map_data, trajectories, vehicle_count, initial_rul,
                 random_empty_dispatch=False, rul_step_seconds=TICKS_PER_TIME_STEP,
                 maintain_time=6 * 3600, broken_time=48 * 3600):
        self.trajectories = trajectories
        self.vehicle_count = vehicle_count
        self.initial_rul = initial_rul
        self.rul_step_seconds = rul_step_seconds
        super().__init__(truck_id=truck_id, map_data=map_data,
                         random_empty_dispatch=random_empty_dispatch,
                         maintain_time=maintain_time, broken_time=broken_time)

    def _reset_engine(self):
        self.eng_id = random.randint(1, self.vehicle_count)
        with np.load(self.trajectories / f"vehicle_{self.eng_id}.npz") as vehicle:
            self.vehicle_id = int(vehicle["vehicle_id"].item())
            self.predicted_rul = vehicle["predicted_rul"]
            time = vehicle["time_step"]
            repair_time = vehicle["repair_time"].item()
        # Convert absolute offsets once to avoid accumulating floating-point error.
        self.readout_ticks = np.rint((time - time[0]) * self.rul_step_seconds).astype(np.int64)
        self.repair_tick = round((repair_time - time[0]) * self.rul_step_seconds)
        self.eng_len = len(time)
        self.rul = self.initial_rul

    def _advance_engine(self):
        self.driving_time += 1
        while (self.eng_vary_time + 1 < self.eng_len
               and self.readout_ticks[self.eng_vary_time + 1] <= self.driving_time):
            self.eng_vary_time += 1
            prediction = self.predicted_rul[self.eng_vary_time]
            self.rul = self.initial_rul if np.isnan(prediction) else float(prediction)
        if self.driving_time >= self.repair_tick:
            self.broken_flag = True
            self.operable_flag = False
            self.state = "repair"
            self.recover_flag = 2
