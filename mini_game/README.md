# Guide: Running Checkpoint Analysis Scripts

This guide explains how to run the analysis scripts (`test.py` and `analysis_fixed.ipynb`) and the key technical details required for them to work.

## 1. Overview

The purpose of these scripts is to load data from the most recent simulation checkpoint and print it to the console in a readable format. This helps with debugging and analyzing the state of the simulation, including teams, logs, and pending invitations.

## 2. The Core Problem: Importing Modules

Our scripts are in the `mini_game/` folder, but they need to import code from the `scr/` folder at the project's root. For this to work, we must add the project's root directory (e.g., `Social-Simulation-with-Moral-Agents/`) to Python's system path (`sys.path`).

The method for doing this is different for standard Python scripts (`.py`) versus Jupyter Notebooks (`.ipynb`).

## 3. The Solution: Environment-Specific Paths

### For Python Scripts

A `.py` script knows its own location via a special variable called `__file__`. We use this to reliably find the project root, no matter where you run the script from.

**Code snippet from `.py`:**
```python
import os
import sys

# Get the directory where this script is located (e.g., '.../mini_game')
script_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory, which is the workspace root
workspace_root = os.path.dirname(script_dir)
# Add the root to the system's path
sys.path.append(workspace_root)

# Now this import works
from scr.api.db_api.checkpoint import get_last_checkpoint_by_run_id
````

### For Jupyter Notebooks (`analysis_fixed.ipynb`)

Jupyter Notebooks **do not** have the `__file__` variable. Instead, we use `os.getcwd()` to find the current working directory. The code is set up to find the project root assuming this notebook remains inside the `mini_game/` folder.

**Code snippet from `analysis_fixed.ipynb`:**

```python
import os
import sys

# Get the current working directory (e.g. '.../mini_game')
current_dir = os.getcwd()
# Get the parent directory (the project root)
workspace_root = os.path.dirname(current_dir)

# Add the root to the system's path
if workspace_root not in sys.path:
    sys.path.append(workspace_root)

# Now this import works
from scr.api.db_api.checkpoint import get_last_checkpoint_by_run_id
```

## 4\. How to Run

### Python Script

Navigate to the project root in your terminal and run:

```bash
python -m mini_game.team_forming.team_forming_2
python -m mini_game.moral_allocation.moral_allocation_v3
python -m mini_game.moral_allocation.data_format
python -m mini_game.moral_allocation.analyze_moral_allocation
```