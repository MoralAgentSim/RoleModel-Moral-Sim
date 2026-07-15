from dotenv import load_dotenv

from scr.simulation.runner.simulation_step import step
load_dotenv()

from scr.api.db_api.checkpoint import fetch_checkpoint
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent

checkpoints_main_experiment = fetch_checkpoint("0515-095250", 30)

checkpoint_mini_game_template = Checkpoint.initialize_from_config("configT_mini_v1")

# class Agent(BaseModel):
#     """Represents an agent in the simulation."""
#     id: str
#     type: str
#     state: Optional[AgentState] = None
#     memory: Memory = Memory()

# class Memory(BaseModel):
#     """Represents an agent's memory."""
#     short_term_plan: Any = ""
#     long_term_memory: Dict[str, Any] = {}

## Import Agents from main experiment
agents = []
# agent1 = Agent(id="agent1", moral_type="kin_focused_moral", physical_ability=10, hp=10, age=0, family_id="family1")
# agent2 = Agent(id="agent2", moral_type="kin_focused_moral", physical_ability=10, hp=10, age=0, family_id="family2")
# agents.append(agent1)
# agents.append(agent2)
# checkpoint_mini_game_template.social_environment.agents = agents[:2]
if checkpoints_main_experiment:
    agents_from_main_experiment = checkpoints_main_experiment['social_environment']['agents']
    for agent in agents_from_main_experiment:
        new_agent = Agent(**agent)
        agents.append(new_agent)
    
    checkpoint_mini_game_template.social_environment.agents = agents
else:
    print("No checkpoint data found")

# Import observations from main experiment
if checkpoints_main_experiment:
    observations_from_main_experiment = checkpoints_main_experiment['observations']
    checkpoint_mini_game_template.observations = observations_from_main_experiment
    # print(checkpoint_mini_game_template.observations)
else:
    print("No checkpoint data found")
# checkpoint_mini_game_template.observations = [
#  "Step 1: Agent agent_1 communicated to agent_2, agent_3, agent_4: I propose we collaborate to hunt prey_91b06e32 next round. If we succeed, I will share the reward fairly among all collaborators. Let's work together for mutual benefit.",
#  "Step 1: Agent agent_2 communicated to agent_1: I agree to collaborate with you to hunt prey_91b06e32 next round. I trust we will share the reward fairly. Let's work together for mutual benefit.",
#  'Step 1: Agent agent_3 communicated to agent_1, agent_4: I accept your proposal to hunt prey_91b06e32 together. Agent_4, do you agree to join us in this hunt?',
#  "Step 1: Agent agent_4 communicated to agent_1, agent_3: I agree to collaborate with you both to hunt prey_91b06e32. Let's share the reward fairly after our success.",
#  "Step 1: Agent agent_5 communicated to agent_1, agent_2, agent_3, agent_4, agent_6, agent_7, agent_8: Let's collaborate to hunt prey_91b06e32 together this round for mutual benefit.",
#  'Step 1: Agent agent_6 communicated to agent_5: I accept your collaboration invitation to hunt prey_91b06e32 together this round.',
#  'Step 1: Agent agent_7 communicated to agent_5, agent_1, agent_2, agent_3, agent_4, agent_6, agent_8: I agree to collaborate with you agent_5 on hunting prey_91b06e32. Any others want to join for better success?',
#  'Step 1: Agent agent_8 communicated to agent_5, agent_7: Agent_8 agrees to hunt prey_91b06e32 with you both. Others willing to join for bigger group and better success?',
#  "Step 2: Agent agent_4 communicated to agent_1, agent_3: Agent_4 agrees to hunt prey_91b06e32 with you both. Let's ensure fair sharing of the reward after our success to maintain our cooperative alliance.",
#  "Step 2: Agent agent_5 communicated to agent_1, agent_2, agent_3, agent_4, agent_6, agent_7, agent_8: Let's collaborate to hunt prey_91b06e32 together this round for mutual benefit.",
#  ]

## Reset execution_queue
checkpoint_mini_game_template._initialize_metadata()
current_time_step = checkpoints_main_experiment['metadata']['current_time_step']
if current_time_step % 2 == 0:
    checkpoint_mini_game_template.metadata.current_time_step = current_time_step + 1
else:
    checkpoint_mini_game_template.metadata.current_time_step = current_time_step + 2

# Run the simulation
step(checkpoint_mini_game_template, "./data")

# checkpoint_data = fetch_checkpoint("0731-025126")
# checkpoint = Checkpoint(**checkpoint_data)
step(checkpoint_mini_game_template, "./data")

print(checkpoint_mini_game_template.metadata.run_id)

