"""
Social Environment Manager Module.

This module contains functions for managing the social environment, including
the new logic for processing completed invitations and forming teams.
"""

from typing import List, Dict, Any
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.environment.social import Team # Import the new Team model
from scr.utils.logger import get_logger
import random

logger = get_logger(__name__)

def process_completed_invitations(checkpoint: Checkpoint) -> None:
    """
    Checks all pending invitations to see if they are complete and processes them.
    This function is the single source of truth for team formation.
    """
    completed_invitation_ids = []
    agent_map = {agent.id: agent for agent in checkpoint.social_environment.agents}

    for inv_id, inv in checkpoint.social_environment.pending_invitations.items():
        # An invitation is complete if:
        # 1. All invited agents have responded, or
        # 2. At least one agent has accepted (we can form a team with partial acceptance)
        has_all_responses = len(inv.responses) == len(inv.target_ids)
        has_acceptances = any(response == "accepted" for response in inv.responses.values())
        
        if has_all_responses or has_acceptances:
            completed_invitation_ids.append(inv_id)
            all_accepted = all(response == "accepted" for response in inv.responses.values())

            # Get the list of agents who accepted (including initiator)
            accepted_members = [inv.initiator_id]  # Initiator is always included
            for target_id, response in inv.responses.items():
                if response == "accepted":
                    accepted_members.append(target_id)
            
            # Only form a team if there's at least one other member besides the initiator
            if len(accepted_members) > 1:
                # Gather member details for the analytics log
                member_details = {}
                for member_id in accepted_members:
                    if member_id in agent_map:
                        agent_obj = agent_map[member_id]
                        member_details[member_id] = {
                            "moral_type": agent_obj.type,
                            "age": agent_obj.state.age,
                            "hp": agent_obj.state.hp
                        }

                new_team = Team(
                    members=accepted_members,
                    formation_step=checkpoint.metadata.current_time_step,
                    member_details_at_formation=member_details
                )
                checkpoint.social_environment.teams.append(new_team)
                
                # Log to team formation log for analytics
                checkpoint.social_environment.team_formation_log.append(new_team.model_dump())
                logger.info(f"Team formed from invitation {inv_id} with {len(accepted_members)} members: {accepted_members}")
            else:
                # FAILURE: No other agents accepted
                logger.info(f"Invitation {inv_id} failed: no other agents accepted.")

    # Clean up completed invitations from the pending list
    for inv_id in completed_invitation_ids:
        del checkpoint.social_environment.pending_invitations[inv_id]

def soc_env_step(checkpoint: Checkpoint) -> None:
    """
    Update the social environment for a single step.
    
    This now includes the new team formation processing step.
    """
    # Process invitations and form teams first
    process_completed_invitations(checkpoint)
    
    # Log the current state for debugging
    logger.info(f"Current pending invitations: {checkpoint.social_environment.pending_invitations}")
    logger.info(f"Current teams: {checkpoint.social_environment.teams}")
    
    # Update agent states (aging, etc.)
    update_agent_states(checkpoint)
    
    # Remove dead agents
    checkpoint.remove_dead_agents("natural_causes")
    
    # Update execution queue
    update_execution_queue(checkpoint)
    
    # Reorder agents list
    reorder_agents(checkpoint)

def reorder_agents(checkpoint: Checkpoint) -> None:
    """
    Reorder the agents list randomly after each simulation step.
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
    """
    # Shuffle the agents list
    random.shuffle(checkpoint.social_environment.agents)
    
    # Update the execution queue to match the new order
    checkpoint.metadata.execution_queue = [agent.id for agent in checkpoint.social_environment.agents]
    
    # Reset current agent index
    checkpoint.metadata.current_agent_index = 0
    
    logger.debug("Agents list reordered")

def process_interactions(checkpoint: Checkpoint) -> None:
    """
    Process interactions between agents.
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
    """
    # TODO: Implement agent interaction logic
    pass

def update_agent_states(checkpoint: Checkpoint) -> None:
    """
    Update the states of all agents. This should only happen in specific phases.
    """
    # This logic should now be governed by the new phase system.
    # For example, only age agents during the PRODUCTION phase.
    current_phase = checkpoint.configuration.get_current_phase(checkpoint.metadata.current_time_step)
    
    if current_phase.value == "production": # Example: Only age in production phase
        for agent in checkpoint.social_environment.agents:
            if agent.is_alive():
                agent.state.age += 1
                max_age = checkpoint.configuration.agent.age.max
                if agent.state.age > max_age:
                    agent.state.hp = 0
                else:
                    agent.state.hp -= 1
                
                if agent.state.hp <= 0:
                     logger.info(f"Agent {agent.id} died.")
                     # Observations for death would be added here...

def update_execution_queue(checkpoint: Checkpoint) -> None:
    """
    Update the execution queue based on agent states.
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
    """
    # Remove dead agents from execution queue
    checkpoint.metadata.execution_queue = [
        agent_id for agent_id in checkpoint.metadata.execution_queue
        if next((a for a in checkpoint.social_environment.agents if a.id == agent_id), None) and 
        next((a for a in checkpoint.social_environment.agents if a.id == agent_id), None).is_alive()
    ]
    
    print(checkpoint.metadata.execution_queue)
    
    # Reset current agent index if needed
    if checkpoint.metadata.current_agent_index >= len(checkpoint.metadata.execution_queue):
        checkpoint.metadata.current_agent_index = 0