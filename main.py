"""
Main module for running the Resource and Morality Simulation.

This module serves as the entry point for the simulation, handling command-line arguments
and delegating to the appropriate components.
"""

# Load .env file before any other imports
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

from scr.simulation.cli import (
    parse_cli_args,
    list_available_runs,
    execute_run_simulation,
    execute_resume_simulation,
)
from scr.utils.logger import get_logger, set_global_log_level
import logging
from typing import Dict, Tuple, Optional
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.prompt_manager import Messages

logger = get_logger(__name__)

# Print loaded environment variables for debugging (only keys, not values for security)
logger.info(f"Loaded environment variables: {', '.join([k for k in os.environ.keys() if k.endswith('_API_KEY')])}")

def main() -> Optional[Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]]:
    """
    Main function to parse arguments and run the simulation.
    
    This function:
    1. Parses command-line arguments
    2. Determines which command to execute
    3. Delegates to the appropriate function
    
    Returns:
        Optional[Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]]: If running a simulation, returns a tuple containing:
            - The final checkpoint
            - A dictionary mapping time steps to agent messages
          If just listing runs, returns None
    """
    args = parse_cli_args()
    
    # Set logging level if specified
    if args["log_level"]:
        log_level = getattr(logging, args["log_level"].upper())

        logger.info(f"Log level set to {args['log_level'].upper()}")
    
    result = None
    
    if args["list_runs"]:
        # List available runs
        list_available_runs()
    elif args["resume"]:
        # Resume simulation from the last checkpoint
        result = execute_resume_simulation(
            args["resume"], 
            args["checkpoint_dir"],
            args["max_life_steps"], 
            args["time_step"],
            args["communication_and_sharing_steps"],
            args["checkpoint_dir"],
            args["llm_provider"]
        )
    else:
        # Start a new simulation
        result = execute_run_simulation(
            args["config_dir"],  # Use config directory name
            args["checkpoint_dir"],
            args["max_life_steps"],
            args["communication_and_sharing_steps"],
            args["llm_provider"]
        )
    
    return result

if __name__ == "__main__":
    result = main()
    if result:
        final_checkpoint, all_messages = result
        # Print a summary of the messages
        print("\n===== Simulation Message Summary =====")
        print(f"Run ID: {final_checkpoint.metadata.run_id}")
        print(f"Total Time Steps: {final_checkpoint.metadata.current_time_step-1}")
        print(f"Total Agents: {len(final_checkpoint.social_environment.agents)}")
        
        total_agents_with_messages = 0
        total_messages_count = 0
        
        print("\nMessages by time step:")
        for time_step in sorted(all_messages.keys()):
            agents_messages = all_messages[time_step]
            if agents_messages:
                print(f"  Time Step {time_step}:")
                for agent_id, messages in agents_messages.items():
                    total_agents_with_messages += 1
                    print(f"    - Agent {agent_id}: {len(messages.messages)} message(s)")
                    # Count the total messages
                    total_messages_count += len(messages.messages)
            else:
                print(f"  Time Step {time_step}: No agent messages")
        
        print(f"\nTotal: {total_agents_with_messages} agent-turns with {total_messages_count} total messages")
        