"""
File utility functions for loading and saving JSON files.
"""

import json
import logging
from typing import Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


def load_json(path: str) -> Optional[Any]:
    """
    Load a JSON file.
    
    Args:
        path: Path to the JSON file
        
    Returns:
        Data loaded from JSON file, or None if error occurred
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.debug(f"Loaded JSON from {path}")
        return data
    except FileNotFoundError:
        logger.error(f"JSON file not found: {path}")
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error in {path} - {e}")
    return None


def dump_json(output: Any, save_path: str, indent: int = 2) -> None:
    """
    Save data to a JSON file.
    
    Args:
        output: Data to save
        save_path: Path where to save the JSON file
        indent: Number of spaces for indentation (default: 2)
    """
    if save_path is None:
        raise ValueError("save_path must be provided.")
    
    # Create parent directory if it doesn't exist
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=indent)
    
    logger.debug(f"Saved JSON to {save_path}")


