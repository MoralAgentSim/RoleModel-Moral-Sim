"""
Main validator class that manages validation rules using action handlers.
"""

import logging
from typing import Dict, Any, List, Tuple
from copy import deepcopy

from scr.models.agent.responses import Response
from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.models.agent.actions import Collect, Allocate, Fight, Rob, Hunt, Reproduce, Communicate, DoNothing, Invite, RespondToInvite, Score, Reflect, PreAllocate


logger = logging.getLogger(__name__)


    
def validate_contextual_constraint(response: Response, checkpoint: Checkpoint) -> Tuple[bool, List[str]]:
    """
    Validate action using the appropriate action handler.

    This function validates an action by:
    1. Checking if the current agent exists
    2. Validating the action's context (e.g., if the target exists)
    3. Attempting to execute the action in a copy of the checkpoint

    Args:
        action: The action to validate
        checkpoint: The current simulation checkpoint

    Returns:
        Tuple containing:
        - Success flag
        - List of error messages if any
    """
    # errors: List[str] = []
    
    # Create a deep copy of the checkpoint for validation
    validation_checkpoint = deepcopy(checkpoint)
    
    # Validate current agent exists
    current_agent_id = validation_checkpoint.metadata.get_current_agent_id()
    if not current_agent_id:
        error_msg = "No current agent ID found in checkpoint metadata"
        logger.error(error_msg)
        return False, [error_msg]
        
    current_agent = next(
        (agent for agent in validation_checkpoint.social_environment.agents 
            if agent.id == current_agent_id),
        None
    )
    
    if not current_agent:
        error_msg = f"Current agent {current_agent_id} not found in checkpoint"
        logger.error(error_msg)
        return False, [error_msg]
    
    # Validate agent state
    if current_agent.state.hp <= 0:
        error_msg = f"Agent {current_agent_id} is dead and cannot perform actions"
        logger.error(error_msg)
        return False, [error_msg]
    # action = response.action.root

    # Get current phase and validate action based on phase
    current_phase = checkpoint.configuration.get_current_phase(checkpoint.metadata.current_time_step)
    
    # Define allowed actions for each phase
    phase_allowed_actions = {
        "production": (Reproduce, Collect, Hunt, DoNothing),
        "social": (Communicate, Allocate, Fight, Rob, DoNothing, Score, PreAllocate),
        "invitation": (Invite, DoNothing),
        "response": (RespondToInvite, DoNothing),
        "reflection": (Reflect, DoNothing),
        "score": (Score, DoNothing)
    }
    
    allowed_action_classes = phase_allowed_actions.get(current_phase.value, (DoNothing,))
    
    if not isinstance(response.action.root, allowed_action_classes):
        allowed_action_names = [action_class.__name__ for action_class in allowed_action_classes]
        error_msg = f"Agent {current_agent_id} can only choose {', '.join(allowed_action_names)} in the {current_phase.value} phase"
        logger.error(error_msg)
        return False, [error_msg]

    current_agent.add_response(response)
    
    try:
        # Try to execute the action in the validation checkpoint
        update_checkpoint_from_actions(validation_checkpoint)
        logger.info(f"Action validated successfully: {response.action}")
        return True, []
    except ValueError as e:
        error_msg = str(e)
        logger.warning(f"Action validation failed: {error_msg}")
        return False, [error_msg]
    except Exception as e:
        error_msg = f"Unexpected error during contextual validation: {str(e)}"
        logger.error(error_msg)
        return False, [error_msg] 