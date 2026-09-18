'''
Author: Si-Yuan Huang siyuan.huang@quantgroup.com
Date: 2025-04-10 15:37:29
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-11 03:54:59
FilePath: /code/policy_learning_pipline/robot_learning/policy/pi0/utils/convert_pi0_jax_to_state_dict.py
Description: Convert Pi0 JAX checkpoint to PyTorch state_dict.

'''
import jax
# import jax.numpy as jnp
import torch
import orbax.checkpoint as ocp
import numpy as np
from pathlib import Path
from jax.sharding import SingleDeviceSharding

def flatten_for_npz(tree, parent_key=""):
    out = {}
    for k, v in tree.items():
        new_key = f"{parent_key}/{k}" if parent_key else k
        if isinstance(v, dict):
            out.update(flatten_for_npz(v, new_key))
        else:
            out[new_key] = np.array(v)
    return out

def slice_initial_orbax_checkpoint(checkpoint_dir: str):
    params_path = Path(checkpoint_dir).resolve()
    checkpointer = ocp.PyTreeCheckpointer()

    metadata = checkpointer.metadata(params_path)
    print("Metadata keys:", list(metadata.keys()))

    params_name = "params"

    item = {params_name: metadata[params_name]}
    device = jax.local_devices()[0]
    sharding = SingleDeviceSharding(device)
    restored = checkpointer.restore(
        params_path,
        ocp.args.PyTreeRestore(
            item=item,
            restore_args=jax.tree_util.tree_map(
                lambda _: ocp.ArrayRestoreArgs(
                    restore_type=jax.Array,
                    sharding=sharding,
                ),
                item,
            ),
            transforms={},
        ),
    )
    params = restored[params_name]

    return params

def convert_pi0_checkpoint(checkpoint_dir: str, output_path: str):
    # Break down orbax ckpts
    initial_params = slice_initial_orbax_checkpoint(checkpoint_dir=checkpoint_dir)
    
    # Process projection params
    torch.save(initial_params, output_path)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Path to the ocdbt checkpoint"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save converted weights to"
    )
    args = parser.parse_args()
    convert_pi0_checkpoint(args.checkpoint_dir, args.output_path)
