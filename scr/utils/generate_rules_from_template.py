#!/usr/bin/env python3
import json
import os
import re
import argparse
from scr.utils.logger import get_logger

# Initialize logger
logger = get_logger(__name__)

def load_json(file_path):
    """Load JSON data from a file."""
    with open(file_path, 'r') as f:
        return json.load(f)

def get_value_from_path(data, path):
    """Get a value from a nested dictionary using a dot-separated path."""
    keys = path.split('.')
    value = data
    for key in keys:
        if key in value:
            value = value[key]
        else:
            return None
    return value

def replace_placeholders(template, settings):
    """Replace placeholders in the template with values from settings."""
    # Find all placeholders in the format {path.to.value}
    placeholders = re.findall(r'\{([^}]+)\}', template)
    
    # Replace each placeholder with its value
    result = template
    for placeholder in placeholders:
        if '\n' not in placeholder or ':' not in placeholder:
            if placeholder == 'resource.prey.max_hp':
                value = get_value_from_path(settings, 'resource.prey.hp') * get_value_from_path(settings, 'resource.abundance') + 3
            elif placeholder == 'resource.prey.num_agents_to_kill':
                value = get_value_from_path(settings, 'resource.prey.difficulty') * 2
            else:
                value = get_value_from_path(settings, placeholder)
            if value is not None:
                result = result.replace(f'{{{placeholder}}}', str(value))
            else:
                print(f"Warning: Could not find value for placeholder {placeholder}")
    
    return result

def generate_rules_file(template_content, settings_data, output_path):
    """
    Generate rules file from template and settings
    
    Args:
        template_content (str): Content of the template file
        settings_data (dict): Settings data loaded from settings.json
        output_path (str): Path where the output will be saved
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Generate the rules
        rules = replace_placeholders(template_content, settings_data)
        
        # Create output directory if it doesn't exist
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Write the rules
        with open(output_path, 'w') as f:
            f.write(rules)
            
        print(f"Generated rules at {output_path}")
        return True
    except Exception as e:
        print(f"Error generating rules: {str(e)}")
        return False

def generate_rules_for_config_dir(config_dir, template_path=None):
    """
    Generate rules.txt for a specific config directory using settings.json in that directory.
    
    Args:
        config_dir (str): Path to the config directory (e.g., 'config/config_00')
        template_path (str, optional): Path to the template file. If None, uses the default.
    
    Returns:
        bool: True if successful, False otherwise
        
    Raises:
        FileNotFoundError: If settings.json or template file is not found
        ValueError: If template content is empty or settings.json is invalid
    """
    try:
        # Get the base directory of the project
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        
        # If config_dir is relative to the 'config' directory, make it absolute
        if not os.path.isabs(config_dir):
            if not config_dir.startswith('config/'):
                config_dir = os.path.join('config', config_dir)
            config_dir = os.path.join(base_dir, config_dir)
        
        # Ensure config_dir exists
        if not os.path.exists(config_dir):
            raise FileNotFoundError(f"Config directory not found: {config_dir}")
        
        # Construct path to settings.json in the config directory
        settings_path = os.path.join(config_dir, 'settings.json')
        
        # Ensure settings.json exists
        if not os.path.exists(settings_path):
            raise FileNotFoundError(f"Settings file not found at {settings_path}")
        
        # Determine template path if not provided
        if template_path is None:
            template_path = os.path.join(config_dir, 'rules_template.txt')
        
        # Ensure template file exists
        if not os.path.exists(template_path):
            logger.error(f"Template file not found at {template_path}")
            return False
        
        # Load settings and template
        settings_data = load_json(settings_path)
        
        with open(template_path, 'r') as f:
            template_content = f.read()
            
        if not template_content:
            raise ValueError("Template file is empty")
        
        # Construct output path for rules.txt in prompts directory
        prompts_dir = os.path.join(config_dir, 'prompts')
        
        # Ensure prompts directory exists, create if not
        if not os.path.exists(prompts_dir):
            os.makedirs(prompts_dir)
            
        output_path = os.path.join(prompts_dir, 'rules.txt')
        
        # Generate the rules file (this will overwrite any existing file)
        return generate_rules_file(template_content, settings_data, output_path)
        
    except Exception as e:
        print(f"Error generating rules for config directory {config_dir}: {str(e)}")
        return False

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Generate rules.txt from template and settings.json')
    parser.add_argument('--template', '-t', help='Path to the template file')
    parser.add_argument('--settings', '-s', help='Path to the settings.json file')
    parser.add_argument('--output', '-o', help='Path for the output rules.txt file')
    parser.add_argument('--config-dir', '-c', help='Generate rules for a specific config directory',default="config/configA_z3_withStrategy_noGMem")
    
    args = parser.parse_args()
    
    # If config directory is specified
    if args.config_dir:
        generate_rules_for_config_dir(args.config_dir)
        return
    

    # If specific files are provided
    elif args.settings:
        # Load the template
        template_path = args.template
        try:
            with open(template_path, 'r') as f:
                template_content = f.read()
        except FileNotFoundError:
            print(f"Error: Template file not found at {template_path}")
            return
    
        try:
            settings = load_json(args.settings)
            
            # Determine output path
            if args.output:
                output_path = args.output
            else:
                output_path = os.path.join(os.path.dirname(args.settings), 'rules.txt')
            
            generate_rules_file(template_content, settings, output_path)
        except Exception as e:
            print(f"Error: {str(e)}")
    else:
        print("Error: Either --settings, --discover, or --config-dir must be specified")
        return

if __name__ == "__main__":
    main() 