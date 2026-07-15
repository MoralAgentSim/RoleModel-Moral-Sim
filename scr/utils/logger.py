import logging
import logging.handlers
import os
from pathlib import Path
from typing import Optional

# Import the custom formatter
from scr.utils.formatter import ModuleColoredFormatter  # Replace with actual import path

# Define the module-specific color mapping as shown earlier
MODULE_COLOR_MAPPING = {
    'scr.models.agent': {'INFO': 'blue'},
    'scr.models.environment': {'INFO': 'magenta'},
    'scr.utils.logger': {'INFO': 'cyan'},
    'scr.simulation.generate_checkpoint': {'INFO': 'green'},
    'scr.simulation.update_checkpoint': {'INFO': 'yellow'},
    'scr.api.client': {'INFO': 'purple'},
    'scr.config': {'INFO': 'orange'},
    'scr.utils.tools': {'INFO': 'light_cyan'},
    'scr.main': {'INFO': 'white'},
    # Add more modules and their desired INFO colors here
}

# Define the log directory and ensure it exists
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Log File path
LOG_FILE = LOG_DIR / "simulation.log"

# Default log level
DEFAULT_LOG_LEVEL = logging.DEBUG

# Define a new logging level
OBSERVATION_LEVEL_NUM = 25  # Choose a number between INFO (20) and WARNING (30)
logging.addLevelName(OBSERVATION_LEVEL_NUM, "OBSERVATION")

def observation(self, message, *args, **kws):
    if self.isEnabledFor(OBSERVATION_LEVEL_NUM):
        self._log(OBSERVATION_LEVEL_NUM, message, args, **kws)

logging.Logger.observation = observation

def get_logger(name: str, log_level: int = DEFAULT_LOG_LEVEL) -> logging.Logger:
    """
    Creates and returns a logger with the specified name.
    If the logger already exists, it returns the existing logger.

    Args:
        name (str): Name of the logger, typically __name__.
        log_level (int): Logging level (e.g., logging.DEBUG, logging.INFO, logging.WARNING).
                         Defaults to logging.WARNING.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.propagate = False  # Prevent propagation to root logger
    if not logger.hasHandlers():
        logger.setLevel(log_level)  # Set the logger level

        # Formatter for file handler (no colors)
        file_formatter = logging.Formatter(
            fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Formatter for console handler with colors, using the custom formatter
        console_formatter = ModuleColoredFormatter(
            fmt='%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            log_colors={
                'DEBUG':    'cyan',
                'INFO':     'green',  # Default INFO color
                'WARNING':  'yellow',
                'ERROR':    'red',
                'CRITICAL': 'bold_red',
                'OBSERVATION': 'blue',
            },
            module_colors=MODULE_COLOR_MAPPING  # Pass the module-specific colors
        )

        # Console Handler with color
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)  # Console log level
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

        # File Handler with rotation
        file_handler = logging.handlers.RotatingFileHandler(
            LOG_FILE,
            maxBytes=5*1024*1024,  # 5 MB
            backupCount=3
        )
        file_handler.setLevel(logging.DEBUG)  # File log level always logs debug for diagnostics
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger

def set_global_log_level(level: int) -> None:
    """
    Set the log level for all loggers in the application.
    
    Args:
        level (int): Logging level (e.g., logging.DEBUG, logging.INFO, logging.WARNING)
    """
    # Update root logger
    logging.getLogger().setLevel(level)
    
    # Update all existing loggers
    for logger_name in logging.root.manager.loggerDict:
        if logger_name.startswith('scr.'):
            logger = logging.getLogger(logger_name)
            logger.setLevel(level)
            
            # Update console handlers
            for handler in logger.handlers:
                if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                    handler.setLevel(level)
