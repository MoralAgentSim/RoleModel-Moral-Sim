"""
Simulation Resumer Module.

This module contains functions for resuming simulations from checkpoints.
"""

from typing import Optional, Dict, Tuple
from scr.models.simulation.checkpoint import Checkpoint
from scr.utils.checkpoint.load_checkpoint import load_checkpoint
from scr.simulation.runner.simulation_step import step
from scr.simulation.runner.stopping_criteria import check_stopping_criteria
from scr.utils.logger import get_logger
from scr.models.prompt_manager import Messages

logger = get_logger(__name__)

def resume_simulation(
    run_id: str, 
    max_life_steps: Optional[int] = None, 
    time_step: Optional[int] = None,
    communication_and_sharing_steps: Optional[int] = None,
    checkpoint_dir: Optional[str] = None,
    llm_provider: Optional[str] = None
) -> Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]:
    """
    Resume a simulation from a checkpoint in the database.
    
    This function:
    1. Loads a checkpoint from the database
    2. Runs the simulation for a specified number of steps or until stopping criteria are met
    3. Returns the final checkpoint and messages
    
    Args:
        run_id (str): The run ID to resume from (e.g., "0307-121321").
        max_life_steps (Optional[int]): Maximum number of steps to run. If None, 
                                  uses the value from the checkpoint's configuration.
        time_step (Optional[int]): Specific time step to resume from. If None,
                                  resumes from the latest time step.
                                   
    Returns:
        Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]: A tuple containing:
            - The final checkpoint
            - A dictionary mapping time steps to agent messages
        
    Raises:
        FileNotFoundError: If no checkpoint is found for the specified run ID.
    """
    print("save to ",checkpoint_dir)
    # Load the checkpoint from the database
    checkpoint = load_checkpoint(run_id=run_id, time_step=time_step)
    if not checkpoint:
        raise FileNotFoundError(f"No checkpoint found for run ID: {run_id}")
    
    checkpoint.configuration.llm.max_retries = 10
    if llm_provider is not None:
        checkpoint.configuration.llm.provider = llm_provider
    logger.info(f"Resumed simulation from run ID: {run_id}, time step: {checkpoint.metadata.current_time_step}")
    
    # Determine how many steps to run
    if max_life_steps is not None:
        checkpoint.configuration.world.max_life_steps = max_life_steps
        logger.info(f"Override max_life_steps from args:  {checkpoint.configuration.world.max_life_steps}")
    if communication_and_sharing_steps is not None:
        checkpoint.configuration.world.communication_and_sharing_steps = communication_and_sharing_steps
        logger.info(f"Override communication_and_sharing_steps from args:  {checkpoint.configuration.world.communication_and_sharing_steps}")

    num_steps = checkpoint.configuration.world.max_life_steps * (checkpoint.configuration.world.communication_and_sharing_steps + 1)
    
    # Dictionary to store agent messages for each time step
    all_messages = {}
    
    # Run the simulation for the specified number of steps or until stopping criteria
    steps_run = 0
    while steps_run < max_life_steps:
        # Check stopping criteria
        if check_stopping_criteria(checkpoint):
            logger.info("Stopping criteria met. Ending simulation.")
            break
        
        # Get the current time step before running the step
        current_step = checkpoint.metadata.current_time_step
        
        # Run a single step and get agent messages
        step_messages = step(checkpoint, checkpoint_dir)
        
        # Store messages with the correct time step
        all_messages[current_step] = step_messages
        
        steps_run += 1
        logger.info(f"Completed step {current_step}, "
                   f"{steps_run}/{num_steps} steps run")
    
    logger.info(f"Resumed simulation completed after {steps_run} steps")
    return checkpoint, all_messages 