"""
Simulation Step Module.

This module contains functions for executing a single step of the simulation.
"""

from scr.models.prompt_manager.agent_view import create_agent_view
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.simulation.phases import SimulationPhase
from scr.simulation.agent_decision.agent import save_messages_alongside_checkpoint
from scr.simulation.agent_decision.message_saver import save_debug_messages
from scr.simulation.env_manager.phy_env_manager import phy_env_step
from scr.simulation.env_manager.soc_env_manager import soc_env_step
from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.simulation.agent_decision import agent_decide_actions
from scr.utils.logger import get_logger
from scr.utils.checkpoint.save_checkpoint import save_checkpoint
from scr.models.prompt_manager import Messages
from typing import Dict, List
import os

logger = get_logger(__name__)

def step(checkpoint: Checkpoint, checkpoint_dir:str) -> Dict[str, Messages]:
    """
    Execute a synchronized simulation step.
    
    A synchronized simulation step consists of:
    1. PHASE 1: All agents make decisions based on current world state (no action execution)
    2. PHASE 2: All agents execute their stored decisions simultaneously
    3. Updating the social environment (agent states, interactions)
    4. Updating the physical environment (resources, crises)
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        
    Returns:
        Dict[str, Messages]: A dictionary mapping agent IDs to their conversation messages
    """
    # Ensure metadata is initialized
    assert checkpoint.metadata is not None, "Checkpoint metadata must be initialized"
    assert checkpoint.configuration is not None, "Checkpoint configuration must be initialized"
    
    # Dictionary to store messages for each agent
    agent_messages = {}
    
    # PHASE 1: DECISION COLLECTION
    # All agents make decisions without any action execution
    for i, agent_id in enumerate(checkpoint.metadata.execution_queue):
        # Set agent as current for decision-making
        checkpoint.metadata.current_agent_index = i
        
        # Agent makes decision (stores in response_history)
        _, messages = agent_decide_actions(checkpoint)
        agent_messages[agent_id] = messages
        
        # Save messages
        save_messages_alongside_checkpoint(messages, checkpoint, agent_id, 
                                         base_dir=os.path.join(checkpoint_dir, "messages"))
    
    # PHASE 2: ACTION EXECUTION
    # Execute all stored decisions simultaneously
    for i, agent_id in enumerate(checkpoint.metadata.execution_queue):
        # Set agent as current for action execution
        checkpoint.metadata.current_agent_index = i
        
        try:
            # Execute the stored decision (actions already verified in phase 1)
            update_checkpoint_from_actions(checkpoint)
        except Exception as e:
            # Catch all conflicts and continue with other agents
            logger.info(f"Conflicts in action execution for agent {agent_id}: {e}")
        # finally:
            # Save checkpoint after action
            # save_checkpoint(checkpoint, os.path.join(checkpoint_dir, "checkpoints"))

    # PHASE 3: ENVIRONMENT UPDATES
    soc_env_step(checkpoint)
    current_phase = checkpoint.configuration.get_current_phase(checkpoint.metadata.current_time_step)
    if current_phase == SimulationPhase.PRODUCTION:
        phy_env_step(checkpoint)
    save_checkpoint(checkpoint, os.path.join(checkpoint_dir, "checkpoints"))
    # Reset agent index for next step
    checkpoint.metadata.current_agent_index = 0
    # Increment time step after all processing is complete
    checkpoint.metadata.current_time_step += 1
    
    return agent_messages