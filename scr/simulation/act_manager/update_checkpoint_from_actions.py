from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.actions import Collect, Allocate, Fight, Hunt, Reproduce, Communicate, Rob, DoNothing, Invite, RespondToInvite, Score, Reflect, PreAllocate
from scr.utils.logger import get_logger
from scr.models.agent.agent import Agent
from scr.simulation.act_manager.action_handler.collect import collect
from scr.simulation.act_manager.action_handler.reproduce import reproduce
from scr.simulation.act_manager.action_handler.communicate import communicate
from scr.simulation.act_manager.action_handler.fight import fight
from scr.simulation.act_manager.action_handler.rob import rob
from scr.simulation.act_manager.action_handler.hunt import hunt
from scr.simulation.act_manager.action_handler.doNothing import do_nothing
from scr.simulation.act_manager.action_handler.allocate import allocate
from scr.simulation.act_manager.action_handler.invite import invite
from scr.simulation.act_manager.action_handler.respond_to_invite import respond_to_invite
from scr.simulation.act_manager.action_handler.score import score
from scr.simulation.act_manager.action_handler.reflect import reflect   
from scr.simulation.act_manager.action_handler.preallocate import preallocate

# Initialize logger
logger = get_logger(__name__)

# Update checkpoint based on responses
def update_checkpoint_from_actions(checkpoint: Checkpoint, debug: bool = False):
    """Updates checkpoint based on agent responses."""
    agent_id = checkpoint.metadata.get_current_agent_id()
    # Find agent in social environment
    agent = next((agent for agent in checkpoint.social_environment.agents if agent.id == agent_id), None)
    if agent:
            
        # Get the last response and extract the action from it
        response = agent.response_history[-1]
        action = response.action.root
        
        if isinstance(action, Collect):
            collect(checkpoint, agent, action)
                    
        elif isinstance(action, Allocate):
            allocate(checkpoint, agent, action)

        elif isinstance(action, PreAllocate):
            preallocate(checkpoint, agent, action)

        elif isinstance(action, Fight):
            fight(checkpoint, agent, action)
                    
        elif isinstance(action, Reproduce):
            reproduce(checkpoint, agent, action)
        
        elif isinstance(action, Communicate):
            communicate(checkpoint, agent, action)

        elif isinstance(action, Rob):
            rob(checkpoint, agent, action)
            
        elif isinstance(action, Hunt):
            hunt(checkpoint, agent, action)
            
        elif isinstance(action, DoNothing):
            do_nothing(checkpoint, agent, action)
            
        elif isinstance(action, Invite):
            invite(checkpoint, agent, action)
            
        elif isinstance(action, RespondToInvite):
            respond_to_invite(checkpoint, agent, action)

        elif isinstance(action, Score):
            score(checkpoint, agent, action)

        elif isinstance(action, Reflect):
            reflect(checkpoint, agent, action)

        # Remove any dead prey animals after the action is handled
        checkpoint.physical_environment.remove_dead_prey()
        
        # Spawn new prey with a small chance each time step
        checkpoint.physical_environment.spawn_new_prey()

