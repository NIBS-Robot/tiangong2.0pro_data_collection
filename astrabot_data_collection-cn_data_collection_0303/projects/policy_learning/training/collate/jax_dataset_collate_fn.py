"""
Author: jihai
Date: 2025-05-10
Description: JAX-compatible collate functions for DataLoader
"""
import numpy as np
import jax
from typing import Dict, List, Any
from robot_common.constants import PROMPT_PREFIX
from policy_learning.training.collate.dataset_collate_fn import BaseCollator
from dataclasses import dataclass


def jax_collate_fn(items):
    """Collate the batch elements into batched numpy arrays.
    Make sure to convert to numpy arrays before stacking since some of the incoming elements
    may be JAX arrays.
    """
    return jax.tree.map(lambda *x: np.stack(np.asarray(x), axis=0), *items)


# Register as a subclass of BaseCollator
@BaseCollator.register_subclass("jax_prompt_collator")
@dataclass(frozen=True)
class JaxPromptAsListCollator(BaseCollator):
    """
    A collate function that combines the functionality of PromptAsListCollator 
    with JAX-compatible collation.
    
    This keeps prompts as a list (without stacking them) while converting 
    all other data to batched numpy arrays using JAX tree mapping.
    """
    
    def __call__(self, batch: List[Dict[str, Any]]):
        # First extract prompts from each item
        prompts = [d.pop(PROMPT_PREFIX) for d in batch if PROMPT_PREFIX in d]
        
        # Use JAX collate on the remaining data
        processed_batch = jax_collate_fn(batch)
        
        # Add prompts back as a list if any were found
        if prompts:
            processed_batch[PROMPT_PREFIX] = prompts
            
        return processed_batch