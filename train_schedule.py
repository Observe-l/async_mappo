#!/usr/bin/env python
import sys
import os
import random
import wandb
import socket
import setproctitle
import numpy as np
from pathlib import Path

import torch

from onpolicy.config import get_config

# from onpolicy.envs.gridworld.GridWorld_Env import GridWorldEnv

from onpolicy.envs.env_wrappers import ScheduleEnv

def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.scenario_name == "scania_schedule":
                from onpolicy.envs.scania_schedule.schedule import async_scheduling
            elif all_args.scenario_name == "rul_schedule":
                from onpolicy.envs.rul_schedule.schedule import async_scheduling
            elif all_args.scenario_name == "map_schedule":
                from onpolicy.envs.schedule.map_schedule import async_scheduling
            else:
                from onpolicy.envs.schedule.schedule import async_scheduling
            env = async_scheduling(all_args)
            return env
        return init_env

    return ScheduleEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            if all_args.scenario_name == "scania_schedule":
                from onpolicy.envs.scania_schedule.schedule import async_scheduling
            elif all_args.scenario_name == "rul_schedule":
                from onpolicy.envs.rul_schedule.schedule import async_scheduling
            elif all_args.scenario_name == "map_schedule":
                from onpolicy.envs.schedule.map_schedule import async_scheduling
            else:
                from onpolicy.envs.schedule.schedule import async_scheduling
            env = async_scheduling(all_args)
            return env
        return init_env

    return ScheduleEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])


def parse_args(args, parser):
    parser.add_argument('--scenario_name', type=str, default='rul_schedule', help="Which scenario to run on")
    parser.add_argument('--project_name', type=str, default='async-RUL', help="wandb project name")
    parser.add_argument('--num_agents', type=int, default=12, help="number of trucks")
    parser.add_argument('--max_steps', type=int, default=800, help="Max step of each episode and max env step")
    parser.add_argument("--use_single_reward", action='store_true', default=False,
                        help="use single reward")
    parser.add_argument("--use_complete_reward", action='store_true', default=True,
                        help="use complete reward")            
    parser.add_argument("--use_merge", action='store_true', default=False,
                        help="use merge information")
    parser.add_argument("--use_merge_plan", action='store_true', default=False,
                        help="use merge information")
    parser.add_argument("--use_constrict_map", action='store_true', default=False,
                        help="use merge information")
    parser.add_argument("--use_multiroom", action='store_true', default=False,
                        help="use multiroom")
    parser.add_argument("--use_irregular_room", action='store_true', default=False,
                        help="use irregular room")
    parser.add_argument("--use_random_pos", action='store_true', default=False,
                        help="use complete reward")   
    parser.add_argument("--use_time_penalty", action='store_true', default=False,
                        help="use time penalty")    
    parser.add_argument("--use_overlap_penalty", action='store_true', default=False,
                        help="use time penalty")
    parser.add_argument("--use_intrinsic_reward", action='store_true', default=False,
                        help="use intrinsic reward")   
    parser.add_argument("--use_fc_net", action='store_true', default=False,
                        help="use mlp net")  
    parser.add_argument("--use_agent_id", action='store_true', default=False,
                        help="use mlp net")  
    parser.add_argument("--use_global_goal", action='store_true', default=False,
                        help="use global map to choose goal")   
    parser.add_argument("--use_orientation", action='store_true', default=False,
                        help="use agents' orientation info")         
    parser.add_argument("--visualize_input", action='store_true', default=False,
                        help="by default, do not render the env during training. If set, start render. Note: something, the environment has internal render process which is not controlled by this hyperparam.")
    parser.add_argument("--use_up_agents", action='store_true', default=False,
                        help="use_up_agents")         
    parser.add_argument("--use_down_agents", action='store_true', default=False,
                        help="by default.")
    parser.add_argument('--up_agents_step', type=int, default=100, help="local_goal_step")
    parser.add_argument('--down_agents_step', type=int, default=100, help="local_goal_step")
    parser.add_argument('--use_discrect', default = False, action='store_true')
    parser.add_argument('--use_agent_obstacle',action='store_true', default=False)
    # eval by time step
    parser.add_argument('--use_time', default=False, action='store_true')
    # parser.add_argument('--max_timestep', default=200., type=float)
    parser.add_argument('--grid_goal', default = False, action='store_true')
    parser.add_argument('--goal_grid_size', default=4, type=int)
    parser.add_argument('--cnn_trans_layer', type=str, default='1,3,1,1')
    parser.add_argument('--attn_depth', type=int, default=2, help="""attn_depth""")
    parser.add_argument('--use_stack', default = False, action='store_true')
    parser.add_argument('--astar_cost_mode', default = 'normal', choices = ['normal', 'utility'])
    parser.add_argument('--asynch', default=True, action='store_true', help="asynchronized execution")

    parser.add_argument('--reset_buffer', default = False, action='store_true', help="Use RUL in state")
    parser.add_argument('--schedule_baseline', choices=('async', 'ippo', 'sync'), default='async')
    parser.add_argument('--dispatch_interval_seconds', type=int, default=120)
    parser.add_argument('--async_batch_transitions', type=int, default=0,
                        help="Collect complete Scania episodes up to this PPO transition budget")
    parser.add_argument('--latest_checkpoint', type=Path,
                        help="Save a resumable training checkpoint after each completed episode")
    parser.add_argument('--resume_checkpoint', type=Path,
                        help="Resume asynchronous PPO from a trusted training checkpoint")

    # RUL prediction
    parser.add_argument('--rul_state', default = True, action='store_true', help="Use RUL in state")
    parser.add_argument('--use_rul_agent', default = True, action='store_true', help="Use agent to predict RUL")
    parser.add_argument('--learn_maintenance', action='store_true',
                        help="Let the policy choose maintenance instead of using a RUL threshold")
    parser.add_argument('--scania_warmup_rul', type=float, default=200.0,
                        help="Scania RUL observation before the first complete input window")
    parser.add_argument('--scania_rul_step_seconds', type=int,
                        help="Driving seconds per Scania dataset time step (default: 600)")
    parser.add_argument('--scania_random_empty_dispatch', action='store_true',
                        help="Send Scania trucks to a random raw-material factory after unloading")
    parser.add_argument('--scania_cmapss_episode_stop', action='store_true',
                        help="Use the C-MAPSS decision cap and simulation horizon for Scania episodes")
    parser.add_argument('--no_episode_debug', action='store_true',
                        help="Skip per-truck episode debug CSVs")
    parser.add_argument('--scania_episode_hours', type=int,
                        help="Override the Scania simulation-hour limit")
    parser.add_argument('--scania_broken_hours', type=int, default=48)
    parser.add_argument('--scania_maintenance_hours', type=int, default=6)
    parser.add_argument('--scania_od_measurements', type=Path,
                        help="Complete SUMO route CSV overriding the Scania travel times")
    parser.add_argument('--network_seed', type=int,
                        help="Seed PyTorch independently of the environment seed")
    parser.add_argument('--scania_position_only', action='store_true',
                        help="Use only the current factory ID as each Scania truck's observation")
    parser.add_argument('--scania_cmapss_observation', action='store_true',
                        help="Use the 243-feature C-MAPSS observation layout for Scania")
    parser.add_argument('--scania_discount_exclude_downtime', action='store_true',
                        help="Pause each truck's discount clock during maintenance and repair")
    parser.add_argument('--rul_threshold', default = 7, type=float, help="RUL threshold for automatic maintenance")
    parser.add_argument('--unload_reward_coefficient', type=float, default=0.5,
                        help="Individual reward per unit of cargo unloaded")
    parser.add_argument('--cmapss_legacy_env', action='store_true',
                        help="Use the exp observation and empty-truck dispatch in the C-MAPSS environment")
    discount = parser.add_mutually_exclusive_group()
    discount.add_argument('--simulation_time_discount', action='store_true',
                          help="Discount shared async rollouts by elapsed simulation seconds")
    discount.add_argument('--step_discount', action='store_true',
                          help="Discount by decision steps, overriding the Scania time-discount default")
    parser.add_argument('--output_root', type=Path, help="Root directory for simulation logs and policy outputs")
    parser.add_argument('--exp_type', type=str, default='rul_threshold_7', help="experiment name")

    all_args = parser.parse_known_args(args)[0]
    if not np.isfinite(all_args.unload_reward_coefficient) or all_args.unload_reward_coefficient < 0:
        parser.error("--unload_reward_coefficient must be finite and nonnegative")
    if all_args.schedule_baseline != 'async' and (
            all_args.scenario_name != 'scania_schedule' or not all_args.async_batch_transitions
            or all_args.algorithm_name != 'mappo' or all_args.use_single_network
            or all_args.dispatch_interval_seconds <= 0 or all_args.use_policy_vhead):
        parser.error("Scania baselines require recurrent batched MAPPO and a positive dispatch interval")
    if all_args.schedule_baseline == 'ippo':
        all_args.use_centralized_V = False
    if all_args.schedule_baseline == 'sync' and (
            not all_args.scania_episode_hours or not all_args.simulation_time_discount
            or all_args.scania_discount_exclude_downtime or not all_args.use_centralized_V):
        parser.error("Synchronous MAPPO requires a fixed episode horizon, centralized critic and full time discount")
    if all_args.latest_checkpoint or all_args.resume_checkpoint:
        if not all_args.async_batch_transitions or all_args.use_single_network or all_args.algorithm_name != "mappo":
            parser.error("Training checkpoints require the shared asynchronous MAPPO batch mode")
        if all_args.resume_checkpoint and all_args.model_dir:
            parser.error("--resume_checkpoint and --model_dir cannot be combined")
    if all_args.async_batch_transitions and (
            all_args.async_batch_transitions < 0 or all_args.scenario_name != "scania_schedule"
            or not all_args.share_policy or all_args.n_rollout_threads != 1
            or not all_args.use_recurrent_policy or not all_args.use_gae):
        parser.error("--async_batch_transitions requires a positive budget, Scania, one rollout environment, shared recurrent PPO and GAE")

    if all_args.simulation_time_discount and (
            not all_args.share_policy or all_args.scenario_name not in ("rul_schedule", "scania_schedule")):
        parser.error("--simulation_time_discount requires --share_policy with rul_schedule or scania_schedule")
    if all_args.cmapss_legacy_env and all_args.scenario_name != "rul_schedule":
        parser.error("--cmapss_legacy_env requires rul_schedule")
    if all_args.scania_random_empty_dispatch and all_args.scenario_name != "scania_schedule":
        parser.error("--scania_random_empty_dispatch requires scania_schedule")
    if all_args.scania_cmapss_episode_stop and all_args.scenario_name != "scania_schedule":
        parser.error("--scania_cmapss_episode_stop requires scania_schedule")
    if all_args.scania_episode_hours is not None and (
            all_args.scenario_name != "scania_schedule" or all_args.scania_episode_hours <= 0):
        parser.error("--scania_episode_hours requires scania_schedule and a positive integer")
    if all_args.scania_position_only and all_args.scenario_name != "scania_schedule":
        parser.error("--scania_position_only requires scania_schedule")
    if (all_args.scania_cmapss_observation or all_args.scania_discount_exclude_downtime) and all_args.scenario_name != "scania_schedule":
        parser.error("Scania observation and downtime options require scania_schedule")
    if all_args.scania_cmapss_observation and all_args.scania_position_only:
        parser.error("Choose either the C-MAPSS observation layout or position only")
    if all_args.scania_discount_exclude_downtime and not all_args.simulation_time_discount:
        parser.error("--scania_discount_exclude_downtime requires --simulation_time_discount")
    if all_args.learn_maintenance:
        all_args.use_rul_agent = False
    if not np.isfinite(all_args.scania_warmup_rul) or all_args.scania_warmup_rul < 0:
        parser.error("--scania_warmup_rul must be finite and nonnegative")
    if all_args.scania_rul_step_seconds is not None and (
            all_args.scenario_name != "scania_schedule" or all_args.scania_rul_step_seconds <= 0):
        parser.error("--scania_rul_step_seconds requires scania_schedule and a positive integer")
    if min(all_args.scania_broken_hours, all_args.scania_maintenance_hours) <= 0:
        parser.error("Scania downtime must be positive")
    if all_args.scania_od_measurements is not None and all_args.scenario_name != "scania_schedule":
        parser.error("--scania_od_measurements requires scania_schedule")
    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    # if all_args.algorithm_name == "rmappo" or all_args.algorithm_name == "rmappg":
    #     assert (all_args.use_recurrent_policy or all_args.use_naive_recurrent_policy), ("check recurrent policy!")
    # elif all_args.algorithm_name == "mappo" or all_args.algorithm_name == "mappg":
    #     assert (all_args.use_recurrent_policy == False and all_args.use_naive_recurrent_policy == False), ("check recurrent policy!")
    # else:
    #     raise NotImplementedError

    # cuda
    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    # run dir
    if all_args.output_root is None:
        run_dir = Path(__file__).resolve().parent.parent / "results" / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name
    else:
        run_dir = all_args.output_root / all_args.exp_type / "policy"
    if not run_dir.exists():
        os.makedirs(str(run_dir))

    # wandb
    if all_args.use_wandb:
        wandb.login()
        run = wandb.init(config=all_args,
                         project=all_args.project_name,
                         name=str(all_args.algorithm_name) + "_" +
                         str(all_args.experiment_name),
                         dir=str(run_dir),
                         job_type="training")
    else:
        if not run_dir.exists():
            curr_run = 'run1'
        else:
            exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in run_dir.iterdir() if str(folder.name).startswith('run')]
            if len(exst_run_nums) == 0:
                curr_run = 'run1'
            else:
                curr_run = 'run%i' % (max(exst_run_nums) + 1)
        run_dir = run_dir / curr_run
        if not run_dir.exists():
            os.makedirs(str(run_dir))

    setproctitle.setproctitle(str(all_args.algorithm_name) + "-" + \
        str(all_args.env_name) + "-" + str(all_args.experiment_name) + "@" + str(all_args.user_name))

    # seed
    network_seed = all_args.seed if all_args.network_seed is None else all_args.network_seed
    torch.manual_seed(network_seed)
    torch.cuda.manual_seed_all(network_seed)
    np.random.seed(all_args.seed)
    if all_args.scenario_name == "scania_schedule" or all_args.cmapss_legacy_env:
        random.seed(all_args.seed)

    # env init
    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None
    num_agents = all_args.num_agents
    all_args.episode_length = all_args.max_steps
    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir
    }

    # run experiments
    if all_args.schedule_baseline == 'ippo':
        from onpolicy.runner.shared.independent_schedule_runner import IndependentScheduleRunner as Runner
    elif all_args.schedule_baseline == 'sync':
        from onpolicy.runner.shared.synchronous_schedule_runner import SynchronousScheduleRunner as Runner
    elif all_args.share_policy:
        from onpolicy.runner.shared.schedule_runner import ScheduleRunner as Runner
        print("share policy")
    else:
        from onpolicy.runner.separated.schedule_runner import ScheduleRunner as Runner
        print("separated policy")

    runner = Runner(config)
    runner.run()
    
    # post process
    envs.close()
    if all_args.use_eval and eval_envs is not envs:
        eval_envs.close()

    if all_args.use_wandb:
        run.finish()
    else:
        runner.writter.export_scalars_to_json(str(runner.log_dir + '/summary.json'))
        runner.writter.close()


if __name__ == "__main__":
    main(sys.argv[1:])
