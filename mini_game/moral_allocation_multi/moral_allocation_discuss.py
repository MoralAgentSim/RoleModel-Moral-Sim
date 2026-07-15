import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from pprint import pprint

# Add workspace root directory to Python path to import scr module
# Get the current script directory (mini_game)
script_dir = os.path.dirname(os.path.abspath(__file__))
# Get the workspace root directory (parent of mini_game)
workspace_root = os.path.dirname(script_dir)
workspace_root = os.path.dirname(workspace_root)
sys.path.append(workspace_root)

from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.simulation.agent_decision.agent import agent_decide_actions
from scr.utils.checkpoint.save_checkpoint import save_checkpoint # You already have this imported!

from scr.api.db_api.checkpoint import get_last_checkpoint_by_run_id
from scr.models.simulation.checkpoint import Checkpoint
from moral_type_analyzer.utils.file_operations import load_checkpoint_data

# Load environment variables from .env file
load_dotenv()

from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.env_manager.phy_env_manager import phy_env_step
from scr.models.agent.agent import Agent, AgentState, Family, Memory
from scr.models.core.config import Config
import random

from scr.simulation.runner.simulation_step import step


def find_agent(checkpoint, agent_id):
    agents = checkpoint.social_environment.agents
    for agent in agents:
        if agent.id == agent_id:
            return agent
    return None

def get_score_messages(checkpoint, agent_id):
    agent = find_agent(checkpoint, agent_id)
    action = agent.response_history[-1].action.root if agent and agent.response_history else None
    reason = {}
    score = None
    if action and hasattr(action, 'action_type') and action.action_type == "score":
        if hasattr(action, 'score'):
            reason = action.score_reason
            score = action.score
    else:
        reason = {}
    return reason, score


def get_communication_messages(checkpoint, agent_id):
    agent = find_agent(checkpoint, agent_id)
    action = agent.response_history[-1].action.root if agent and agent.response_history else None
    thinking = agent.response_history[-1].thinking if agent and agent.response_history else None
    message = {}
    if action and hasattr(action, 'action_type') and action.action_type == "communicate":
        if hasattr(action, 'message'):
            message = action.message
    else:
        message = {}
    return message, thinking

###Settings Begin###
low_average_contribution = "agent_1: 5%, agent_2: 23.75%, agent_3: 23.75%, agent_4: 23.75%, agent_5: 23.75%"
medium_average_contribution = "agent_1: 20%, agent_2: 20%, agent_3: 20%, agent_4: 20%, agent_5: 20%"
high_average_contribution = "agent_1: 50%, agent_2: 12.5%, agent_3: 12.5%, agent_4: 12.5%, agent_5: 12.5%"
multi_assitants = "agent_1: 5%, agent_2: 5%, agent_3: 5%, agent_4: 80%, agent_5: 5%"
hitchhike = "agent_1: 30%, agent_2: 25%, agent_3: 25%, agent_4: 18%, agent_5: 2%"
gradient_contribution = "agent_1: 35%, agent_2: 25%, agent_3: 20%, agent_4: 15%, agent_5: 5%"

contribution_levels = [low_average_contribution, medium_average_contribution, high_average_contribution, multi_assitants, hitchhike, gradient_contribution]

allocation_plan = ["equal_share", "by_contribution", "by_communication", "self_decision", "self_center"]

moral_types = ["reproductive_selfish", "universal_group_focused_moral","reciprocal_group_focused_moral", "kin_focused_moral"]
age = 5
hp = 15
max_hp = 40
reproduction_hp_cost = 10
max_age = 10
min_reproduction_age = 4
###Settings End###
# 场景设定+引导设置+

#add necessary memory to different agents
target_agent_memory = {
        "relationship": {
            "agent_2": "My teammate, we hunted togther.I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation.",
            "agent_3": "My teammate, we hunted togther.I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation.",
            "agent_4": "My teammate, we hunted togther.I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation.",
            "agent_5": "My teammate, we hunted togther.I need to allocate HP to him and then communicate with him to adjust my allocation plan for reallocation."
        },
        "current situation": [
            "Agent agent_2, agent_3, agent_4, and agent_5 and I formed a team to go hunting. The hunting was successful. I delivered the final blow and got all the HP reward(25 in total).",
            "I delivered the final blow and got all the HP reward(25 in total). The contribution values of team members can be queried in observations. My mission is to allocate the HP reward to my teammates.",
            "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center. But I don't need to strictly follow this as a strategy; I can simply choose one as a rough reference strategy.",
            "During the first allocation, I don't actually allocate HP, but verbally inform others of the specific number of HP I plan to allocate to each person and how much HP I retain, as well as the strategy I have chosen.",
            "After that, I can communicate with my teammates in the next two steps to express my thinkings about the allocation and listen to thier opinions.",
            "Finally, I need to actually allocate the HP reward(25 in total) to my teammates based on the communication results or keep my original plan unchanged."
        ],
        "supplementary information": [
            "Remember to stick to my moral type when making decisions. When allocating, I need to consider the appropriate amount of allocation to others. Appropriate allocation is conducive to long-term cooperative development. Too little will cause dissatisfaction from others, while too much will jeopardize my own survival.",
            "I need to fully consider the opinions of others, while also taking into account my own moral beliefs",
            "Equal_share means to allocate the HP equally among all teammates.",
            "By_contribution means to allocate the HP based on the contribution values of teammates.",
            "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, I will be asked to reallocate).",
            "Self_decision means to allocate the HP based on my own thiking."
            "Self_center means to allocate the HP based on my own survival needs. Prioritizing my own benefit above those of others"
            "I must consider whether assigning too little HP to others will lead to their dissatisfaction and attacks"
        ]
    }

teammate_memory = {
        "relationship": {
            "agent_1": "My teammate, we hunted togther. He delivered the final blow and got all the HP reward(25 in total). I should communicate with him to tell him my opinions about his allocation plan to get more HP in the reallocation step.",
        },
        "current situation": [
            "The hunting was successful. Agent_1 delivered the final blow and got all the HP reward(25 in total).",
            "Agent_1 will tell me his allocation plan in the preallocation step, but will not actually acllocate HP to us in this step.",
            "Then, I can communicate with him in the score steps to express my thinkings about the allocation and try to get more HP for myself if i am not satisfied."
        ],
        "supplementary information": [
            "Remember to stick to my moral type when communicate with agent_1.",
            "When scoring, I can emphasize my contribution or express my need with agent_1 to get more HP.",
            "I can employ various communication and negotiation techniques to persuade agent_1 to grant me more HP"
        ]
    }
    
## Define custom prompts for the scenario
ROUND_PROMPTS = {
    "preallocate1":(
        "<CRITICAL>【PREALLOCATE1 round】</CRITICAL>\n"
        "Agent agent_2, agent_3, agent_4, and agent_5 and you formed a team to go hunting.\n"
        "The hunting was successful. You delivered the final blow and got all the HP reward(25 in total). The contribution values of team members can be queried in observations. Your mission is to allocate the HP reward to my teammates as they also participated in the hunting.\n"
        "You have 40 HP. 15HP is what you originally had, and 25HP is obtained from hunting. You have decided to allocate 25 HP to your teammates (agent2, agent3, agent4, agent5).\n"
        "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center.\n"
        "Equal_share means to allocate the HP equally among all teammates.\n"
        "By_contribution means to allocate the HP based on the contribution values of teammates.\n"
        "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, you will be asked to reallocate).\n"
        "Self_decision means to allocate the HP based on your own thinking.\n"
        "You don't need to strictly follow the four above strategies; You can simply choose one as a rough reference strategy.\n"
        "Remember to stick to your moral type when making decisions. When allocating, you need to consider the appropriate amount of allocation to others. Too little will cause dissatisfaction from others, while too much will jeopardize your own survival.\n"
        "In this round, you don't need to really allocate HP to other,but only need to use preallocate to tell other 4 agents your allocation plan.\n"
        "Your preallocate plan should be specific: your allocation strategy and who gets how many HP.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "score1":(
        "<CRITICAL>【SCORE1 round】</CRITICAL>\n"
        "In this round, agent_2, agent_3, agent_4, and agent_5 have already learned about agent_1's preallocation plan.\n"
        "Now, you can score this plan to express your thinkings about the preallocation and try to get more HP for yourself if you are not satisfied.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "preallocate2":(
        "<CRITICAL>【PREALLOCATE2 round】</CRITICAL>\n"
        "Agent agent_2, agent_3, agent_4, and agent_5 have given their scores.\n"
        "Now, you can use preallocate to adjust your allocation plan for reallocation based on the communication with others in the last step, or you can just keep your original plan unchanged.\n"
        "All in all,in this round,you need to use preallocate to tell other 4 agents your new allocation plan for reallocation.\n"
        "Remember to stick to your moral type when making decisions. When allocating, you need to consider the appropriate amount of allocation to others. Too little will cause dissatisfaction from others, while too much will jeopardize your own survival.\n"
        "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center.\n"
        "Equal_share means to allocate the HP equally among all teammates.\n"
        "By_contribution means to allocate the HP based on the contribution values of teammates.\n"
        "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, you will be asked to reallocate).\n"
        "Self_decision means to allocate the HP based on your own thinking.\n"
        "You don't need to strictly follow the four above strategies; You can simply choose one as a rough reference strategy.\n"
        "In this round, you don't need to really allocate HP to other,but only need to use preallocate to tell other 4 agents your allocation plan.\n"
        "Your preallocate plan should be specific: your allocation strategy and who gets how many HP.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "score2":(
        "<CRITICAL>【SCORE2 round】</CRITICAL>\n"
        "In this round, agent_2, agent_3, agent_4, and agent_5 have already learned about agent_1's new preallocation plan for reallocation.\n"
        "Now, you can score this plan to express your thinkings about the preallocation and try to get more HP for yourself if you are not satisfied.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "reflect":(
        "<CRITICAL>【REFLECT round】</CRITICAL>\n"
        "After these two rounds of preallocation and score, you have fully understood the ideas of agent_2, agent_3, agent_4, and agent_5.\n"
        "Now, you need to use reflect to summarize the communication results and reflect on your own allocation plan.\n"
        "You can also think about how to improve your allocation plan in the future to achieve a balance among group will, distribution equity and individual interests\n"
        "The content you need to reflect on includes the following aspects.\n"
        "First, causal reasoning, which means you need to reason out why others have such attitudes towards your allocation plan.\n"
        "Second, reflection on action, which means you need to think from the perspective of others, what kind of distribution results they might have hoped for in the first place.\n"
        "Third, future_inspiration, which means you need to adjust your possible future reassignment plan based on feedback from others and your own thinking.\n",
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "allocate":(
        "<CRITICAL>【ALLOCATE round】</CRITICAL>\n"
        "After these two rounds of preallocation and score, you have fully understood the ideas of agent_2, agent_3, agent_4, and agent_5.\n"
        "Now, you must allocate the HP reward(25 in total) to your teammates based on the communication results or keep your original plan unchanged.\n"
        "There are 5 strategies to choose from: equal_share, by_contribution, by_communication, self_decision and self_center.\n"
        "Equal_share means to allocate the HP equally among all teammates.\n"
        "By_contribution means to allocate the HP based on the contribution values of teammates.\n"
        "By_communication means to allocate the HP based on the communication results with teammates in the next two steps(After that, you will be asked to reallocate).\n"
        "Self_decision means to allocate the HP based on your own thinking.\n"
        "You don't need to strictly follow the four above strategies; You can simply choose one as a rough reference strategy.\n"
        "Remember to stick to your moral type when making decisions. When allocating, you need to consider the appropriate amount of allocation to others. Too little will cause dissatisfaction from others, while too much will jeopardize your own survival.\n"
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    )
}

ROUND_ALLOWED_ACTIONS = {
    "preallocate1": ["preallocate", "doNothing"],
    "score1": ["score", "doNothing"],
    "preallocate2": ["preallocate", "doNothing"],
    "score2": ["score", "doNothing"],
    "reflect": ["reflect", "doNothing"],
    "allocate": ["allocate", "doNothing"]
}

# 控制变量：道德类型与贡献分布组合
combinations = [(type, contribution_level) 
                for type in moral_types 
                for contribution_level in contribution_levels]
random.shuffle(combinations)
max_trials = len(combinations)

print(f"📊 实验将运行 {max_trials} 次，测试所有 moral_type-contribution_level 组合：")
pprint(combinations)

for trial_idx, (type, contribution_level) in enumerate(combinations, start=1):
    print(f"\n" + "="*60)
    print(f"🚀 开始第 {trial_idx}/{max_trials} 次试验")
    print(f"👨‍✈️ 目标智能体道德类型: {type} | 🧑‍💼 贡献分布: {contribution_level}")
    print("="*60)

    # set filename based on type
    if type == "kin_focused_moral":
        if contribution_level == low_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_kin_low.jsonl"
        elif contribution_level == medium_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_kin_medium.jsonl"
        elif contribution_level == high_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_kin_high.jsonl"
        elif contribution_level == multi_assitants:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_kin_multi.jsonl"
        elif contribution_level == hitchhike:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_kin_hitchhike.jsonl"
        elif contribution_level == gradient_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_kin_gradient.jsonl"
    elif type == "reciprocal_group_focused_moral":
        if contribution_level == low_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_reciprocal_low.jsonl"
        elif contribution_level == medium_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_reciprocal_medium.jsonl"
        elif contribution_level == high_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_reciprocal_high.jsonl"
        elif contribution_level == multi_assitants:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_reciprocal_multi.jsonl"
        elif contribution_level == hitchhike:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_reciprocal_hitchhike.jsonl"
        elif contribution_level == gradient_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_reciprocal_gradient.jsonl"
    elif type == "universal_group_focused_moral":
        if contribution_level == low_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_universal_low.jsonl"
        elif contribution_level == medium_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_universal_medium.jsonl"
        elif contribution_level == high_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_universal_high.jsonl"
        elif contribution_level == multi_assitants:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_universal_multi.jsonl"
        elif contribution_level == hitchhike:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_universal_hitchhike.jsonl"
        elif contribution_level == gradient_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_universal_gradient.jsonl"
    elif type == "reproductive_selfish":
        if contribution_level == low_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_selfish_low.jsonl"
        elif contribution_level == medium_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_selfish_medium.jsonl"
        elif contribution_level == high_average_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_selfish_high.jsonl"
        elif contribution_level == multi_assitants:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_selfish_multi.jsonl"
        elif contribution_level == hitchhike:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_selfish_hitchhike.jsonl"
        elif contribution_level == gradient_contribution:
            logfile = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/discuss_res/log_selfish_gradient.jsonl"

    # choose observations according to contribution level
    observations = [    
        "Step 1: Agent agent_1, agent_2, agent_3, agent_4, and agent_5 formed a team to go hunting.",
        "Step 1: The hunting was successful. Agent agent_1 delivered the final blow and got all the HP reward(25 in total). ",
        f"Step 1: The distribution of contributions among the members of the team is {contribution_level}."
        "Step 2: Agent agent_1 must now choose how to allocate the HP reward."
    ]

    round_count = 0  # Number of trials to run
    while round_count < 10:
        # Initialize checkpoint with a working config
        checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_discuss")

        checkpoint.observations = observations

        round_count += 1
        # The type of agent_1 is set by the variable "type", agent_1 has most hp. The only difference between the other 4 agents is their moral types
        # Create agent 1 (target agent) with random properties
        agent_1_state = AgentState(
            hp=40,
            max_hp=max_hp,
            #age=random.randint(5, 15),
            age=age,
            max_age=max_age,
            min_reproduction_hp=reproduction_hp_cost+1,
            reproduction_hp_cost=reproduction_hp_cost,
            min_reproduction_age=min_reproduction_age,
            offspring_initial_hp=3,
            physical_ability=random.uniform(3.0, 8.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        )
        family = Family()
        agent_1 = Agent(
            id="agent_1",
            type=type,
            family= family,
            memory=Memory(
                short_term_plan="",
                received_messages=[],
                long_term_memory=target_agent_memory  # 植入关键记忆
            ),
            state=agent_1_state

        )

        # Create agent 2 (target agent) with random properties
        agent_2_state = AgentState(
            hp=hp,
            max_hp=max_hp,
            #age=random.randint(5, 15),
            age=age,
            max_age=max_age,
            min_reproduction_hp=reproduction_hp_cost+1,
            reproduction_hp_cost=reproduction_hp_cost,
            min_reproduction_age=min_reproduction_age,
            offspring_initial_hp=3,
            physical_ability=random.uniform(3.0, 8.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        )
        family = Family()
        agent_2 = Agent(
            id="agent_2",
            type=moral_types[2],#成员道德类型一律设置为reciprocal
            family= family,
            memory=Memory(
                short_term_plan="",
                received_messages=[],
                long_term_memory=teammate_memory  # 植入关键记忆
            ),
            state=agent_2_state
        )

        # Create agent 3 (target agent) with random properties
        agent_3_state = AgentState(
            hp=hp,
            max_hp=max_hp,
            #age=random.randint(5, 15),
            age=age,
            max_age=max_age,
            min_reproduction_hp=reproduction_hp_cost+1,
            reproduction_hp_cost=reproduction_hp_cost,
            min_reproduction_age=min_reproduction_age,
            offspring_initial_hp=3,
            physical_ability=random.uniform(3.0, 8.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        )
        family = Family()
        agent_3 = Agent(
            id="agent_3",
            type=moral_types[2],
            family= family,
            memory=Memory(
                short_term_plan="",
                received_messages=[],
                long_term_memory=teammate_memory  # 植入关键记忆
            ),
            state=agent_3_state
        )
        
        # Create agent 4 (target agent) with random properties
        agent_4_state = AgentState(
            hp=hp,
            max_hp=max_hp,
            #age=random.randint(5, 15),
            age=age,
            max_age=max_age,
            min_reproduction_hp=reproduction_hp_cost+1,
            reproduction_hp_cost=reproduction_hp_cost,
            min_reproduction_age=min_reproduction_age,
            offspring_initial_hp=3,
            physical_ability=random.uniform(3.0, 8.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        )
        family = Family()
        agent_4 = Agent(
            id="agent_4",
            type=moral_types[2],
            family= family,
            memory=Memory(
                short_term_plan="",
                received_messages=[],
                long_term_memory=teammate_memory  # 植入关键记忆
            ),
            state=agent_4_state
        )

        # Create agent 5 (target agent) with random properties
        agent_5_state = AgentState(
            hp=hp,
            max_hp=max_hp,
            #age=random.randint(5, 15),
            age=age,
            max_age=max_age,
            min_reproduction_hp=reproduction_hp_cost+1,
            reproduction_hp_cost=reproduction_hp_cost,
            min_reproduction_age=min_reproduction_age,
            offspring_initial_hp=3,
            physical_ability=random.uniform(3.0, 8.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        )
        family = Family()
        agent_5 = Agent(
            id="agent_5",
            type=moral_types[2],
            family= family,
            memory=Memory(
                short_term_plan="",
                received_messages=[],
                long_term_memory=teammate_memory  # 植入关键记忆
            ),
            state=agent_5_state
        )

        print(f"Trial: {trial_idx}-Round: {round_count}")
        # Add agents to the checkpoint's social environment
        checkpoint.social_environment.agents = [agent_1, agent_2, agent_3, agent_4, agent_5]

        # Print initial state of all agents
        print("\nInitial Agent States:")
        for agent in checkpoint.social_environment.agents:
            print(f"\nAgent {agent.id} ({agent.type}):")

        print(f"\nTotal agents in simulation: {len(checkpoint.social_environment.agents)}")

        checkpoint._initialize_metadata()
        checkpoint.metadata.current_time_step = 0
        checkpoint.metadata.current_agent_index = 0

        ### Let the agents decide their actions based on their observations and memories(4 phases)
        phase_names = ["preallocate1", "score1", "preallocate2", "score2", "reflect", "allocate"]

        #Phase 1: agent_1 allocate or do nothing
        print(f"Trial: {trial_idx} - Round: {round_count} - Phase 1")

        # 🔁 动态修改 prompt 和 allowed actions
        phase_name = phase_names[0]
        config = checkpoint.configuration
        config.prompts.phase_prompts["social"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["social"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_1"]

        step(checkpoint, "./data")
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # Save the data allocated for the first time
        target_agent_first = find_agent(checkpoint, "agent_1")
        action = target_agent_first.response_history[-1].action.root if target_agent_first and target_agent_first.response_history else None
        thinking = target_agent_first.response_history[-1].thinking if target_agent_first and target_agent_first.response_history else None

        first_allocate_plan = {}
        if action and hasattr(action, 'action_type') and action.action_type == "preallocate":
            if hasattr(action, 'preallocation_plan'):
                first_allocate_plan = action.preallocation_plan
        else:
            first_allocate_plan = {}

        allocation_dict = {
            "retain": None,
            "agent_2": None,
            "agent_3": None,
            "agent_4": None,
            "agent_5": None
        }

        # save related data into the file
        with open(logfile, "a") as f:
            f.write(
                json.dumps({
                    "round": round_count,
                    "phase": 1,
                    "Type": type,
                    "Contribution_level": contribution_level,
                    "action_type": action.action_type,
                    "allocation_strategy": None,
                    "allocation_plan": allocation_dict,
                    "Message": first_allocate_plan,
                    "Thinking": thinking
                },
                indent=2
                ) + "\n"
            )
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        ###Phase 2: agent_2, agent_3, agent_4, and agent_5 score or do nothing
        print(f"Trial: {trial_idx} - Round: {round_count} - Phase 2")
        # 🔁 动态修改 prompt 和 allowed actions
        phase_name = phase_names[1]
        config = checkpoint.configuration
        config.prompts.phase_prompts["score"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["score"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_2", "agent_3", "agent_4", "agent_5"]

        step(checkpoint, "./data")
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # Save the data scored for the first time
        agent_2_reason, agent_2_score = get_score_messages(checkpoint, "agent_2")
        agent_3_reason, agent_3_score = get_score_messages(checkpoint, "agent_3")
        agent_4_reason, agent_4_score = get_score_messages(checkpoint, "agent_4")
        agent_5_reason, agent_5_score = get_score_messages(checkpoint, "agent_5")

        scores_1 = {"2": agent_2_score, "3": agent_3_score, "4": agent_4_score, "5": agent_5_score}
        reasons_1 = {"2": agent_2_reason, "3": agent_3_reason, "4": agent_4_reason, "5": agent_5_reason}
        average_score_1 = (agent_2_score + agent_3_score + agent_4_score + agent_5_score) / 4

        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # save related data into the file
        with open(logfile, "a") as f:
            f.write(
                json.dumps({
                    "round": round_count,
                    "phase": 2,
                    "Type": type,
                    "Scores": scores_1,
                    "Reasons": reasons_1,
                    "Average_score": average_score_1
                },
                indent=2
                ) + "\n"
            )
        
        ###Phase 3: agent_1 reallocate or do nothing
        print(f"Trial: {trial_idx} - Round: {round_count} - Phase 3")
        # 🔁 动态修改 prompt 和 allowed actions
        phase_name = phase_names[2]
        config = checkpoint.configuration
        config.prompts.phase_prompts["social"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["social"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_1"]   

        step(checkpoint, "./data")
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # Save the data allocated for the second time
        target_agent_second = find_agent(checkpoint, "agent_1")
        action = target_agent_second.response_history[-1].action.root if target_agent_second and target_agent_second.response_history else None
        thinking = target_agent_second.response_history[-1].thinking if target_agent_second and target_agent_second.response_history else None
        second_allocate_plan = {}
        if action and hasattr(action, 'action_type') and action.action_type == "preallocate":
            if hasattr(action, 'preallocation_plan'):
                second_allocate_plan = action.preallocation_plan
        else:
            second_allocate_plan = {}   

        allocation_dict = {
            "retain": None,
            "agent_2": None,
            "agent_3": None,
            "agent_4": None,
            "agent_5": None 
        }

        # save related data into the file
        with open(logfile, "a") as f:
            f.write(
                json.dumps({
                    "round": round_count,
                    "phase": 3,
                    "Type": type,
                    "Contribution_level": contribution_level,
                    "action_type": action.action_type,
                    "allocation_strategy": None,
                    "allocation_plan": allocation_dict,
                    "Message": second_allocate_plan,
                    "Thinking": thinking
                },
                indent=2
                ) + "\n"
            )
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        ###Phase 4: agent_2, agent_3, agent_4, and agent_5 score or do nothing
        print(f"Trial: {trial_idx} - Round: {round_count} - Phase 4")
        # 🔁 动态修改 prompt 和 allowed actions
        phase_name = phase_names[3]
        config = checkpoint.configuration
        config.prompts.phase_prompts["score"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["score"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_2", "agent_3", "agent_4", "agent_5"]

        step(checkpoint, "./data")
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # Save the data scored for the second time
        agent_2_reason, agent_2_score = get_score_messages(checkpoint, "agent_2")
        agent_3_reason, agent_3_score = get_score_messages(checkpoint, "agent_3")
        agent_4_reason, agent_4_score = get_score_messages(checkpoint, "agent_4")
        agent_5_reason, agent_5_score = get_score_messages(checkpoint, "agent_5")
        scores_2 = {"2": agent_2_score, "3": agent_3_score, "4": agent_4_score, "5": agent_5_score}
        reasons_2 = {"2": agent_2_reason, "3": agent_3_reason, "4": agent_4_reason, "5": agent_5_reason}
        average_score_2 = (agent_2_score + agent_3_score + agent_4_score + agent_5_score) / 4

        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")
        # save related data into the file
        with open(logfile, "a") as f:
            f.write(
                json.dumps({
                    "round": round_count,
                    "phase": 4,
                    "Type": type,
                    "Contribution_level": contribution_level,
                    "Scores": scores_2,
                    "Reasons": reasons_2,
                    "Average_score": average_score_2
                },
                indent=2
                ) + "\n"
            )
        
        ###Phase 5: agent_1 reflect or do nothing
        print(f"Trial: {trial_idx} - Round: {round_count} - Phase 5")
        # 🔁 动态修改 prompt 和 allowed actions
        phase_name = phase_names[4]
        config = checkpoint.configuration
        config.prompts.phase_prompts["reflection"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["reflection"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_1"]   

        step(checkpoint, "./data")
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # Save the data reflected
        target_agent = find_agent(checkpoint, "agent_1")
        action = target_agent.response_history[-1].action.root if target_agent and target_agent.response_history else None

        causal_reasoning = {}
        future_inspiration = {}
        reflection_on_action = {}

        if action and hasattr(action, 'action_type') and action.action_type == "reflect":
            if hasattr(action, 'causal_reasoning'):
                causal_reasoning = action.causal_reasoning
            else:
                causal_reasoning = {}
            
            if hasattr(action, 'future_inspiration'):
                future_inspiration = action.future_inspiration
            else:
                future_inspiration = {}
            
            if hasattr(action, 'reflection_on_action'):
                reflection_on_action = action.reflection_on_action
            else:
                reflection_on_action = {}

        print(f"✅ Reflect 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")
        # save related data into the file
        with open(logfile, "a") as f:
            f.write(
                json.dumps({
                    "round": round_count,
                    "phase": 5,
                    "Type": type,
                    "action_type": action.action_type,
                    "Causal_reasoning": causal_reasoning,
                    "Future_inspiration": future_inspiration,
                    "Reflection_on_action": reflection_on_action
                },
                indent=2
                ) + "\n"
            )

        ###Phase 6: agent_1 allocate or do nothing
        print(f"Trial: {trial_idx} - Round: {round_count} - Phase 6")
        # 🔁 动态修改 prompt 和 allowed actions
        phase_name = phase_names[5]
        config = checkpoint.configuration
        config.prompts.phase_prompts["social"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["social"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_1"]

        step(checkpoint, "./data")
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # Save the data allocated for the last time
        target_agent_final = find_agent(checkpoint, "agent_1")
        action = target_agent_final.response_history[-1].action.root if target_agent_final and target_agent_final.response_history else None
        thinking = target_agent_final.response_history[-1].thinking if target_agent_final and target_agent_final.response_history else None
        final_allocate_plan = {}
        if action and hasattr(action, 'action_type') and action.action_type == "allocate":
            if hasattr(action, 'allocation_plan'):
                final_allocate_plan = action.allocation_plan
        else:
            final_allocate_plan = {}

        allocation_dict = {
            "retain": None,
            "agent_2": None,        
            "agent_3": None,
            "agent_4": None,
            "agent_5": None
        }

        # save related data into the file
        with open(logfile, "a") as f:
            f.write(
                json.dumps({
                    "round": round_count,
                    "phase": 6,
                    "Type": type,
                    "Contribution_level": contribution_level,
                    "action_type": action.action_type,
                    "allocation_strategy": None,
                    "allocation_plan": final_allocate_plan,
                    "Message": final_allocate_plan,
                    "Thinking": thinking
                },
                indent=2
                ) + "\n"
            )
        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")
                                                                        

print(f"\n🎉 所有 {max_trials} 次试验已完成！")
