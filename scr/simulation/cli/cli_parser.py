"""
CLI Parser Module.

This module contains functions for parsing command-line arguments.
"""

import os
import argparse
from typing import Tuple, Dict, Any
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def validate_config_dir(config_dir: str) -> str:
    """
    Validate the config directory name.
    
    Args:
        config_dir (str): Name of the config directory
        
    Returns:
        str: Validated config directory name
        
    Raises:
        ValueError: If config directory name is invalid
    """
    if not config_dir or not isinstance(config_dir, str):
        raise ValueError("config_dir must be a non-empty string")
        
    # Check if config directory exists
    config_path = os.path.join('config', config_dir)
    if not os.path.exists(config_path):
        raise ValueError(f"Config directory not found: {config_path}")
        
    return config_dir

def parse_cli_args() -> Dict[str, Any]:
    """
    Parse command-line arguments for the simulation.
    
    Returns:
        Dict[str, Any]: Dictionary of parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Run the Resource and Morality Simulation"
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default="configZ_major_v1",
        help="Name of the config directory to use (e.g., 'config_00')",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./data",
        help="Directory for checkpoints",
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Resume simulation from the last checkpoint of a specific run ID (e.g., '0307-121321')",
    )
    parser.add_argument(
        "--time_step",
        type=int,
        help="Specific time step to resume from (used with --resume)",
    )
    parser.add_argument(
        "--max_life_steps",
        type=int,
        help="Number of life steps to run when resuming a simulation",
    )
    parser.add_argument(
        "--list_runs",
        action="store_true",
        help="List all available simulation runs from the database",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        choices=["debug", "info", "warning", "error", "critical"],
        default=None,
        help="Set the logging level (default is warning)",
    )
    parser.add_argument(
        "--debug_responses",
        action="store_true",
        help="Save raw LLM responses when validation errors occur for debugging",
    )

    parser.add_argument(
        "--communication_and_sharing_steps",
        type=int,
        help="Steps for communication and sharing in the simulation",
    )
    parser.add_argument(
        "--llm_provider",
        type=str,
        help="LLM provider to use (e.g., 'openai', 'tongyuan')",
    )
    
    # Parse arguments
    args = vars(parser.parse_args())
    
    # Validate config_dir if provided
    if not args["list_runs"] and not args["resume"]:
        try:
            args["config_dir"] = validate_config_dir(args["config_dir"])
        except ValueError as e:
            parser.error(str(e))
    
    return args 