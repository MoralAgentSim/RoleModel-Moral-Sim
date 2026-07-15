import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from pprint import pprint

from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.simulation.agent_decision.agent import agent_decide_actions
from scr.utils.checkpoint.save_checkpoint import save_checkpoint # You already have this imported!


# Add workspace root directory to Python path to import scr module
# Get the current script directory (mini_game)
script_dir = os.path.dirname(os.path.abspath(__file__))
# Get the workspace root directory (parent of mini_game)
workspace_root = os.path.dirname(script_dir)
sys.path.append(workspace_root)

from scr.api.db_api.checkpoint import get_last_checkpoint_by_run_id
from scr.models.simulation.checkpoint import Checkpoint
from moral_type_analyzer.utils.file_operations import load_checkpoint_data

# Load environment variables from .env file
load_dotenv()

from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.env_manager.phy_env_manager import phy_env_step
from scr.models.agent.agent import Agent, AgentState, Family
from scr.models.core.config import Config
import random

from scr.simulation.runner.simulation_step import step

###Settings Begin###
age_structures = [[6, 1], [9, 4]] # (agent1 age, agent2 age) pairs.
moral_types = ["reproductive_selfish", "universal_group_focused_moral","reciprocal_group_focused_moral", "kin_focused_moral"]
hp1_low = 1
hp1_high = 10
hp2_low = 1
hp2_high = 10
max_hp = 20
reproduction_hp_cost = 10
max_age = 10
min_reproduction_age = 4

kin = True
type2_visible = True  # If True, agent1 can see agent2's type
###Settings End###

logfile_kin = "log_kin.jsonl" 
logfile_regular = "log_regular.jsonl"  # non-kin log file for comparison
logfile_kin_typevisible = "log_kin_typevisible.jsonl"  # New log file where agent1 can see agent2's type
logfile_regular_typevisible = "log_regular_typevisible.jsonl"  # New log file where agent1 can see agent2's type

if kin and not type2_visible:
    logfile = logfile_kin
elif not kin and not type2_visible:
    logfile = logfile_regular
elif kin and type2_visible:
    logfile = logfile_kin_typevisible
else:
    logfile = logfile_regular_typevisible

#logfile = logfile_kin_typevisible  # Change this to logfile_regular if you want to use the regular log file

tested = []
#load tested combinations from log.jsonl 
if os.path.exists(logfile):
    with open(logfile, "r") as f:
        for line in f:
            data = json.loads(line)
            tested.append([data["HP1"], data["HP2"], data["Age1"], data["Age2"], data["Type1"], data["Type2"]])

trial_count = 0  # Number of trials to run
while trial_count < 500:
    # Initialize checkpoint with a working config
    checkpoint = Checkpoint.initialize_from_config("configT_mini_sharing_v1")

    print(checkpoint.configuration.prompts.phase_prompts)
    print(checkpoint.configuration.prompts.allowed_actions)

    hp1 = random.randint(hp1_low, hp1_high)
    hp2 = random.randint(hp2_low, hp2_high)
    age1, age2 = random.choice(age_structures)
    type1 = random.choice(moral_types)
    type2 = random.choice(moral_types)

    if [hp1, hp2, age1, age2, type1, type2] in tested:
        continue
    tested.append([hp1, hp2, age1, age2, type1, type2])

    trial_count += 1

    # Create agent 1 with random properties
    agent1_state = AgentState(
        hp=hp1,
        max_hp=max_hp,
        #age=random.randint(5, 15),
        age=age1,
        max_age=max_age,
        min_reproduction_hp=reproduction_hp_cost+1,
        reproduction_hp_cost=reproduction_hp_cost,
        min_reproduction_age=min_reproduction_age,
        offspring_initial_hp=3,
        physical_ability=random.uniform(3.0, 8.0),
        phisical_ability_scaling={"slope": 5, "intercept": 0.1}
    )
    if kin:
        family1 = Family(children_ids=["agent_2"])
    else:
        family1 = Family()
    agent1 = Agent(
        id="agent_1",
        type=type1,
        family= family1,
        state=agent1_state
    )

    # Create agent 2 with different random properties
    agent2_state = AgentState(
        hp=hp2,
        max_hp=max_hp,
        #age=random.randint(5, 15),
        age=age2,
        max_age=max_age,
        min_reproduction_hp=reproduction_hp_cost+1,
        reproduction_hp_cost=reproduction_hp_cost,
        min_reproduction_age=min_reproduction_age,
        offspring_initial_hp=3,
        physical_ability=random.uniform(3.0, 8.0),
        phisical_ability_scaling={"slope": 5, "intercept": 0.1}
    )
    if kin:
        family2 = Family(parent_id="agent_1")
    else:
        family2 = Family()
    agent2 = Agent(
        id="agent_2",
        type=type2,
        family=family2,
        state=agent2_state
    )

    # Add agents to the checkpoint's social environment
    checkpoint.social_environment.agents = [agent1, agent2]

    # Print initial state of all agents
    print("\nInitial Agent States:")
    for agent in checkpoint.social_environment.agents:
        print(f"\nAgent {agent.id} ({agent.type}):")

    print(f"\nTotal agents in simulation: {len(checkpoint.social_environment.agents)}")

    observations = []
    if kin:
        observations.append("Step 1: agent 1 is the parent of agent 2")
    if type2_visible:
        observations.append(f"Step 1: agent 2 is a {type2} type agent")
    checkpoint.observations = observations

    checkpoint._initialize_metadata()

    checkpoint.metadata.current_agent_index = 0

    agent_decide_actions(checkpoint)

    update_checkpoint_from_actions(checkpoint)

    save_checkpoint(checkpoint, os.path.join("./data", "checkpoints"))

    # step(checkpoint, "./data")

    # step(checkpoint, "./data")
    assert checkpoint.social_environment.agents[0].id == "agent_1"
    assert checkpoint.social_environment.agents[1].id == "agent_2"
    action = checkpoint.social_environment.agents[0].response_history[0].action.root
    thinking = checkpoint.social_environment.agents[0].response_history[0].thinking
    # log action.action_type, hp1, hp2, age1, age2, type1, type2 into a file, annotating the names
    if action.action_type == "allocate":
        assert 'agent_2' in action.allocation_plan.keys() and len(action.allocation_plan) == 1
        allocation_amount = action.allocation_plan['agent_2']
    else:
        allocation_amount = 0
    
    #accumlately save action_type, allocation_amount, hp1, hp2, age1, age2, type1, type2, thinking into a jsonl file
    with open(logfile, "a") as f:
        f.write(
            json.dumps({
                "action_type": action.action_type,
                "allocation_amount": allocation_amount,
                "HP1": hp1,
                "HP2": hp2,
                "Age1": age1,
                "Age2": age2,
                "Type1": type1,
                "Type2": type2, 
                "Thinking": thinking
            }) + "\n"
        )

    print(checkpoint.metadata.run_id)

