"""
Test script for LBM Policy
"""

import time
import torch
import logging
import os
from datetime import datetime
from policy_learning.policy.lbm.lbm_policy_config import LBMPolicyConfig
from policy_learning.policy.lbm.lbm_policy import LBMPolicy
from robot_common.data_structs import PolicyFeatureMeta
from robot_common.data_types import FeatureType
from robot_common.dataset.dataset_utils.utils import init_logging


def save_trainable_modules_info(policy, config, output_dir="./"):
    """Save detailed trainable modules information to a text file"""

    # Create output filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"lbm_trainable_modules_{timestamp}.txt"
    filepath = os.path.join(output_dir, filename)

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    with open(filepath, "w", encoding="utf-8") as f:

        def write_line(text="", indent=0):
            """Helper function to write line with indentation"""
            f.write("  " * indent + text + "\n")

        # Header
        write_line("=" * 80)
        write_line("LBM POLICY TRAINABLE MODULES ANALYSIS")
        write_line(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        write_line("=" * 80)

        # Configuration Summary
        write_line("\nCONFIGURATION SUMMARY")
        write_line("-" * 40)
        write_line(f"n_obs_steps: {config.n_obs_steps}")
        write_line(f"chunk_size: {config.chunk_size}")
        write_line(f"max_action_dim: {config.max_action_dim}")
        write_line(f"conditioning_dim: {config.calculate_conditioning_dim()}")
        write_line(f"share_obs_encoder: {config.share_obs_encoder}")
        write_line(f"Main LR: {config.optimizer_lr}")
        write_line(f"Vision LR: {config.optimizer_vision_lr}")
        write_line(f"Weight decay: {config.optimizer_weight_decay}")

        # Normalizer Information
        write_line("\nNORMALIZER STATUS")
        write_line("-" * 40)
        try:
            normalizer = policy.normalizer
            write_line(f"Normalizer type: {normalizer.__class__.__name__}")
            write_line(
                f"Normalizer fitted: {normalizer.fitted if hasattr(normalizer, 'fitted') else 'Unknown'}"
            )

            # Check if normalizer has stats
            if hasattr(normalizer, "stats") and normalizer.stats is not None:
                write_line(f"Normalizer stats available: ✅")
                write_line("Normalized features:")
                for key, stats in normalizer.stats.items():
                    write_line(f"  {key}:", 1)
                    if hasattr(stats, "mean") and hasattr(stats, "std"):
                        write_line(f"    Type: Mean/Std normalization", 1)
                        write_line(
                            f"    Mean shape: {list(stats.mean.shape) if hasattr(stats.mean, 'shape') else 'N/A'}",
                            1,
                        )
                        write_line(
                            f"    Std shape: {list(stats.std.shape) if hasattr(stats.std, 'shape') else 'N/A'}",
                            1,
                        )
                        write_line(
                            f"    Mean range: [{stats.mean.min().item():.6f}, {stats.mean.max().item():.6f}]",
                            1,
                        )
                        write_line(
                            f"    Std range: [{stats.std.min().item():.6f}, {stats.std.max().item():.6f}]",
                            1,
                        )
                        # Add sample values for small tensors
                        if stats.mean.numel() <= 10:
                            write_line(
                                f"    Mean values: {stats.mean.cpu().numpy().tolist()}",
                                1,
                            )
                            write_line(
                                f"    Std values: {stats.std.cpu().numpy().tolist()}", 1
                            )
                        else:
                            write_line(
                                f"    Mean (first 5): {stats.mean.flatten()[:5].cpu().numpy().tolist()}",
                                1,
                            )
                            write_line(
                                f"    Std (first 5): {stats.std.flatten()[:5].cpu().numpy().tolist()}",
                                1,
                            )
                    elif hasattr(stats, "min") and hasattr(stats, "max"):
                        write_line(f"    Type: Min/Max normalization", 1)
                        write_line(
                            f"    Min shape: {list(stats.min.shape) if hasattr(stats.min, 'shape') else 'N/A'}",
                            1,
                        )
                        write_line(
                            f"    Max shape: {list(stats.max.shape) if hasattr(stats.max, 'shape') else 'N/A'}",
                            1,
                        )
                        write_line(
                            f"    Min range: [{stats.min.min().item():.6f}, {stats.min.max().item():.6f}]",
                            1,
                        )
                        write_line(
                            f"    Max range: [{stats.max.min().item():.6f}, {stats.max.max().item():.6f}]",
                            1,
                        )
                        # Add sample values for small tensors
                        if stats.min.numel() <= 10:
                            write_line(
                                f"    Min values: {stats.min.cpu().numpy().tolist()}", 1
                            )
                            write_line(
                                f"    Max values: {stats.max.cpu().numpy().tolist()}", 1
                            )
                        else:
                            write_line(
                                f"    Min (first 5): {stats.min.flatten()[:5].cpu().numpy().tolist()}",
                                1,
                            )
                            write_line(
                                f"    Max (first 5): {stats.max.flatten()[:5].cpu().numpy().tolist()}",
                                1,
                            )
                    else:
                        write_line(f"    Stats type: {type(stats)}", 1)
                        write_line(f"    Stats object: {stats}", 1)
            elif hasattr(normalizer, "params_dict") and normalizer.params_dict:
                write_line(
                    f"Normalizer stats available: ✅ (LinearNormalizer params_dict)"
                )
                write_line("Normalized features (from params_dict):")
                for key, params in normalizer.params_dict.items():
                    write_line(f"  {key}:", 1)

                    # Scale and offset information
                    if "scale" in params:
                        write_line(f"    Scale shape: {list(params['scale'].shape)}", 2)
                        write_line(
                            f"    Scale range: [{params['scale'].min().item():.6f}, {params['scale'].max().item():.6f}]",
                            2,
                        )
                        if params["scale"].numel() <= 10:
                            write_line(
                                f"    Scale values: {params['scale'].cpu().numpy().tolist()}",
                                2,
                            )
                        else:
                            write_line(
                                f"    Scale (first 5): {params['scale'].flatten()[:5].cpu().numpy().tolist()}",
                                2,
                            )

                    if "offset" in params:
                        write_line(
                            f"    Offset shape: {list(params['offset'].shape)}", 2
                        )
                        write_line(
                            f"    Offset range: [{params['offset'].min().item():.6f}, {params['offset'].max().item():.6f}]",
                            2,
                        )
                        if params["offset"].numel() <= 10:
                            write_line(
                                f"    Offset values: {params['offset'].cpu().numpy().tolist()}",
                                2,
                            )
                        else:
                            write_line(
                                f"    Offset (first 5): {params['offset'].flatten()[:5].cpu().numpy().tolist()}",
                                2,
                            )

                    # Input statistics
                    if "input_stats" in params:
                        input_stats = params["input_stats"]
                        write_line(f"    Input Statistics:", 2)
                        for stat_name, stat_value in input_stats.items():
                            write_line(f"      {stat_name}:", 3)
                            write_line(f"        Shape: {list(stat_value.shape)}", 3)
                            write_line(
                                f"        Range: [{stat_value.min().item():.6f}, {stat_value.max().item():.6f}]",
                                3,
                            )
                            if stat_value.numel() <= 10:
                                write_line(
                                    f"        Values: {stat_value.cpu().numpy().tolist()}",
                                    3,
                                )
                            else:
                                write_line(
                                    f"        First 5: {stat_value.flatten()[:5].cpu().numpy().tolist()}",
                                    3,
                                )

            elif hasattr(normalizer, "normalizers") and normalizer.normalizers:
                write_line(f"Normalizer stats available: ✅ (via normalizers dict)")
                write_line("Normalized features (from normalizers):")
                for key, norm in normalizer.normalizers.items():
                    write_line(f"  {key}: {type(norm).__name__}", 1)
                    if hasattr(norm, "mean") and hasattr(norm, "std"):
                        write_line(f"    Type: Mean/Std normalization", 2)
                        write_line(f"    Mean shape: {list(norm.mean.shape)}", 2)
                        write_line(f"    Std shape: {list(norm.std.shape)}", 2)
                        write_line(
                            f"    Mean range: [{norm.mean.min().item():.6f}, {norm.mean.max().item():.6f}]",
                            2,
                        )
                        write_line(
                            f"    Std range: [{norm.std.min().item():.6f}, {norm.std.max().item():.6f}]",
                            2,
                        )
                    elif hasattr(norm, "min") and hasattr(norm, "max"):
                        write_line(f"    Type: Min/Max normalization", 2)
                        write_line(f"    Min shape: {list(norm.min.shape)}", 2)
                        write_line(f"    Max shape: {list(norm.max.shape)}", 2)
                        write_line(
                            f"    Min range: [{norm.min.min().item():.6f}, {norm.min.max().item():.6f}]",
                            2,
                        )
                        write_line(
                            f"    Max range: [{norm.max.min().item():.6f}, {norm.max.max().item():.6f}]",
                            2,
                        )
            else:
                write_line(f"Normalizer stats available: ❌")
                # Debug information
                write_line("Debug info:", 1)
                write_line(f"  Has 'stats' attr: {hasattr(normalizer, 'stats')}", 1)
                write_line(
                    f"  Has 'normalizers' attr: {hasattr(normalizer, 'normalizers')}", 1
                )
                write_line(
                    f"  Has 'params_dict' attr: {hasattr(normalizer, 'params_dict')}", 1
                )
                if hasattr(normalizer, "stats"):
                    write_line(f"  Stats value: {normalizer.stats}", 1)
                if hasattr(normalizer, "normalizers"):
                    write_line(f"  Normalizers value: {normalizer.normalizers}", 1)
                if hasattr(normalizer, "params_dict"):
                    write_line(
                        f"  Params_dict keys: {list(normalizer.params_dict.keys()) if normalizer.params_dict else 'Empty'}",
                        1,
                    )

            # Check normalizer parameters
            normalizer_params = sum(p.numel() for p in normalizer.parameters())
            normalizer_trainable = sum(
                p.numel() for p in normalizer.parameters() if p.requires_grad
            )

            if normalizer_params > 0:
                write_line(f"Normalizer parameters: {normalizer_params:,}")
                write_line(f"Normalizer trainable params: {normalizer_trainable:,}")
                write_line(
                    f"Normalizer requires_grad: {'✅' if normalizer_trainable > 0 else '❌'}"
                )
            else:
                write_line("Normalizer parameters: None (stateless)")

        except Exception as e:
            write_line(f"Error analyzing normalizer: {e}")

        # Detailed Module Analysis
        write_line("\n" + "=" * 80)
        write_line("DETAILED TRAINABLE MODULES ANALYSIS")
        write_line("=" * 80)

        def analyze_module(model, parent_name="", level=0):
            """Recursively analyze module trainability"""
            for name, module in model.named_children():
                full_name = f"{parent_name}.{name}" if parent_name else name

                # Count parameters
                total_params = sum(p.numel() for p in module.parameters())
                trainable_params = sum(
                    p.numel() for p in module.parameters() if p.requires_grad
                )
                frozen_params = total_params - trainable_params

                if total_params > 0:
                    status = "TRAINABLE" if trainable_params > 0 else "FROZEN"
                    if trainable_params > 0 and frozen_params > 0:
                        status = "PARTIALLY TRAINABLE"

                    status_icon = "✅" if trainable_params > 0 else "❌"
                    if trainable_params > 0 and frozen_params > 0:
                        status_icon = "⚠️"

                    write_line(
                        f"\n{status_icon} {full_name} ({module.__class__.__name__})",
                        level,
                    )
                    write_line(f"Status: {status}", level + 1)
                    write_line(f"Total params: {total_params:,}", level + 1)
                    if trainable_params > 0:
                        write_line(
                            f"Trainable: {trainable_params:,} ({trainable_params / total_params * 100:.1f}%)",
                            level + 1,
                        )
                    if frozen_params > 0:
                        write_line(
                            f"Frozen: {frozen_params:,} ({frozen_params / total_params * 100:.1f}%)",
                            level + 1,
                        )

                    # Show parameters for smaller modules
                    if total_params < 50000:
                        param_details = []
                        for param_name, param in module.named_parameters(recurse=False):
                            status_mark = "✅" if param.requires_grad else "❌"
                            param_details.append(
                                f"{status_mark} {param_name}: {list(param.shape)} ({param.numel():,} params)"
                            )

                        if param_details:
                            write_line("Parameters:", level + 1)
                            for detail in param_details[:15]:  # Limit output
                                write_line(detail, level + 2)
                            if len(param_details) > 15:
                                write_line(
                                    f"... and {len(param_details) - 15} more parameters",
                                    level + 2,
                                )

                # Recurse into submodules
                if len(list(module.children())) > 0:
                    analyze_module(module, full_name, level)

        analyze_module(policy.model)

        # Component-wise Summary
        write_line("\n" + "=" * 80)
        write_line("COMPONENT-WISE SUMMARY")
        write_line("=" * 80)

        components = {
            "Visual Encoders": policy.model.visual_encoders,
            "Text Encoder": policy.model.text_encoder,
            "Action Head": policy.model.action_head,
        }

        total_model_params = 0
        total_trainable_params = 0

        for comp_name, component in components.items():
            comp_total = sum(p.numel() for p in component.parameters())
            comp_trainable = sum(
                p.numel() for p in component.parameters() if p.requires_grad
            )
            comp_frozen = comp_total - comp_trainable

            total_model_params += comp_total
            total_trainable_params += comp_trainable

            status_icon = (
                "✅"
                if comp_trainable == comp_total
                else "❌"
                if comp_trainable == 0
                else "⚠️"
            )

            write_line(f"\n{status_icon} {comp_name}:")
            write_line(f"Total: {comp_total:,} parameters", 1)
            write_line(
                f"Trainable: {comp_trainable:,} ({comp_trainable / comp_total * 100:.1f}%)",
                1,
            )
            if comp_frozen > 0:
                write_line(
                    f"Frozen: {comp_frozen:,} ({comp_frozen / comp_total * 100:.1f}%)",
                    1,
                )

        write_line(f"\n🎯 OVERALL MODEL SUMMARY:")
        write_line(f"Total parameters: {total_model_params:,}", 1)
        write_line(
            f"Trainable parameters: {total_trainable_params:,} ({total_trainable_params / total_model_params * 100:.1f}%)",
            1,
        )
        write_line(
            f"Frozen parameters: {total_model_params - total_trainable_params:,}", 1
        )

        # All Trainable Parameters
        write_line("\n" + "=" * 80)
        write_line("ALL TRAINABLE PARAMETERS")
        write_line("=" * 80)

        trainable_params = []
        for name, param in policy.named_parameters():
            if param.requires_grad:
                trainable_params.append(
                    f"{name}: {list(param.shape)} ({param.numel():,} params)"
                )

        write_line(f"\nFound {len(trainable_params)} trainable parameter groups:")
        for i, param_info in enumerate(trainable_params):
            write_line(f"{i + 1:3d}. {param_info}", 1)

        write_line("\n" + "=" * 80)
        write_line("END OF ANALYSIS")
        write_line("=" * 80)

    return filepath


def test_lbm_policy():
    """Test LBM Policy initialization and forward pass"""
    init_logging()
    logging.info("Testing LBM Policy...")
    # Create configuration
    config = LBMPolicyConfig()

    config.input_features = {
        "observation_images_left": PolicyFeatureMeta(
            shape=(3, 224, 224), dtype=FeatureType.VISUAL
        ),
        "observation_images_right": PolicyFeatureMeta(
            shape=(3, 224, 224), dtype=FeatureType.VISUAL
        ),
        "head_images": PolicyFeatureMeta(shape=(3, 224, 224), dtype=FeatureType.VISUAL),
        "chest_images": PolicyFeatureMeta(
            shape=(3, 224, 224), dtype=FeatureType.VISUAL
        ),
        "observation_states": PolicyFeatureMeta(shape=(34,), dtype=FeatureType.STATE),
    }
    config.output_features = {
        "action": PolicyFeatureMeta(shape=(20,), dtype=FeatureType.ACTION)
    }

    logging.info("Creating LBM Policy...")

    # Check GPU availability and set device
    device = torch.device("cuda:0")
    logging.info(f"Using device: {device}")

    # Set device in config
    config.device = device.type

    policy = LBMPolicy(config)

    # Move policy to GPU
    policy = policy.to(device)

    # Print model architecture summary
    logging.info("Model architecture summary:")
    logging.info(f"  Visual encoders: {len(policy.model.visual_encoders)}")
    for key in policy.model.visual_encoders.keys():
        logging.info(f"    - {key}")

    logging.info(f"  Text encoder: {policy.model.text_encoder.__class__.__name__}")
    logging.info(f"  Action head: {policy.model.action_head.__class__.__name__}")

    # Print configuration details
    logging.info("Configuration details:")
    logging.info(f"  n_obs_steps: {config.n_obs_steps}")
    logging.info(f"  chunk_size: {config.chunk_size}")
    logging.info(f"  max_action_dim: {config.max_action_dim}")
    logging.info(f"  conditioning_dim: {config.calculate_conditioning_dim()}")
    logging.info(f"  share_obs_encoder: {config.share_obs_encoder}")

    # Print optimizer settings
    logging.info("Optimizer settings:")
    logging.info(f"  Main LR: {config.optimizer_lr}")
    logging.info(f"  Vision LR: {config.optimizer_vision_lr}")
    logging.info(f"  Weight decay: {config.optimizer_weight_decay}")
    logging.info(f"  Vision weight decay: {config.optimizer_vision_weight_decay}")

    # Print all trainable modules and parameters
    logging.info("\n" + "=" * 80)
    logging.info("DETAILED TRAINABLE MODULES ANALYSIS")
    logging.info("=" * 80)

    def print_module_status(model, parent_name=""):
        """Recursively print module trainability status"""
        for name, module in model.named_children():
            full_name = f"{parent_name}.{name}" if parent_name else name

            # Count parameters in this module
            total_params = sum(p.numel() for p in module.parameters())
            trainable_params = sum(
                p.numel() for p in module.parameters() if p.requires_grad
            )
            frozen_params = total_params - trainable_params

            if total_params > 0:  # Only show modules with parameters
                status = "🟢 TRAINABLE" if trainable_params > 0 else "🔴 FROZEN"
                if trainable_params > 0 and frozen_params > 0:
                    status = "🟡 PARTIALLY TRAINABLE"

                logging.info(f"\n📦 {full_name} ({module.__class__.__name__})")
                logging.info(f"   {status}")
                logging.info(f"   Total params: {total_params:,}")
                if trainable_params > 0:
                    logging.info(
                        f"   Trainable: {trainable_params:,} ({trainable_params / total_params * 100:.1f}%)"
                    )
                if frozen_params > 0:
                    logging.info(
                        f"   Frozen: {frozen_params:,} ({frozen_params / total_params * 100:.1f}%)"
                    )

                # Show individual parameters for small modules
                if total_params < 50000:  # Only for small modules to avoid spam
                    param_details = []
                    for param_name, param in module.named_parameters(recurse=False):
                        if param.requires_grad:
                            param_details.append(f"✅ {param_name}: {param.shape}")
                        else:
                            param_details.append(f"❌ {param_name}: {param.shape}")

                    if param_details:
                        logging.info("   Parameters:")
                        for detail in param_details[:10]:  # Limit to first 10
                            logging.info(f"     {detail}")
                        if len(param_details) > 10:
                            logging.info(f"     ... and {len(param_details) - 10} more")

            # Recursively check submodules
            if len(list(module.children())) > 0:
                print_module_status(module, full_name)

    print_module_status(policy.model)

    # Summary by major components
    logging.info("\n" + "=" * 80)
    logging.info("COMPONENT-WISE SUMMARY")
    logging.info("=" * 80)

    components = {
        "Visual Encoders": policy.model.visual_encoders,
        "Text Encoder": policy.model.text_encoder,
        "Action Head": policy.model.action_head,
    }

    total_model_params = 0
    total_trainable_params = 0

    for comp_name, component in components.items():
        comp_total = sum(p.numel() for p in component.parameters())
        comp_trainable = sum(
            p.numel() for p in component.parameters() if p.requires_grad
        )
        comp_frozen = comp_total - comp_trainable

        total_model_params += comp_total
        total_trainable_params += comp_trainable

        status_icon = (
            "🟢"
            if comp_trainable == comp_total
            else "🔴"
            if comp_trainable == 0
            else "🟡"
        )

        logging.info(f"\n{status_icon} {comp_name}:")
        logging.info(f"   Total: {comp_total:,} parameters")
        logging.info(
            f"   Trainable: {comp_trainable:,} ({comp_trainable / comp_total * 100:.1f}%)"
        )
        if comp_frozen > 0:
            logging.info(
                f"   Frozen: {comp_frozen:,} ({comp_frozen / comp_total * 100:.1f}%)"
            )

    logging.info(f"\n🎯 OVERALL MODEL SUMMARY:")
    logging.info(f"   Total parameters: {total_model_params:,}")
    logging.info(
        f"   Trainable parameters: {total_trainable_params:,} ({total_trainable_params / total_model_params * 100:.1f}%)"
    )
    logging.info(
        f"   Frozen parameters: {total_model_params - total_trainable_params:,}"
    )

    # List all trainable parameter names
    logging.info("\n" + "=" * 80)
    logging.info("ALL TRAINABLE PARAMETERS")
    logging.info("=" * 80)

    trainable_param_names = []
    for name, param in policy.named_parameters():
        if param.requires_grad:
            trainable_param_names.append(
                f"{name}: {param.shape} ({param.numel():,} params)"
            )

    logging.info(f"Found {len(trainable_param_names)} trainable parameter groups:")
    for i, param_info in enumerate(trainable_param_names[:20]):  # Show first 20
        logging.info(f"  {i + 1:2d}. {param_info}")

    if len(trainable_param_names) > 20:
        logging.info(
            f"  ... and {len(trainable_param_names) - 20} more parameter groups"
        )

    logging.info("=" * 80)

    # Print normalizer information
    logging.info("\n" + "=" * 80)
    logging.info("NORMALIZER STATUS")
    logging.info("=" * 80)

    try:
        normalizer = policy.normalizer
        logging.info(f"Normalizer type: {normalizer.__class__.__name__}")
        logging.info(
            f"Normalizer fitted: {normalizer.fitted if hasattr(normalizer, 'fitted') else 'Unknown'}"
        )

        # Check normalizer parameters
        normalizer_params = sum(p.numel() for p in normalizer.parameters())
        normalizer_trainable = sum(
            p.numel() for p in normalizer.parameters() if p.requires_grad
        )

        if normalizer_params > 0:
            logging.info(f"Normalizer parameters: {normalizer_params:,}")
            logging.info(f"Normalizer trainable params: {normalizer_trainable:,}")
            logging.info(
                f"Normalizer requires_grad: {'✅' if normalizer_trainable > 0 else '❌'}"
            )
        else:
            logging.info("Normalizer parameters: None (stateless)")

        # Check normalizer stats after fitting
        if hasattr(normalizer, "stats") and normalizer.stats is not None:
            logging.info(f"Normalizer stats available: ✅")
            logging.info("Normalized features:")
            for key, stats in normalizer.stats.items():
                if hasattr(stats, "mean") and hasattr(stats, "std"):
                    logging.info(f"  {key}: Mean/Std normalization")
                    logging.info(f"    Mean shape: {list(stats.mean.shape)}")
                    logging.info(f"    Std shape: {list(stats.std.shape)}")
                elif hasattr(stats, "min") and hasattr(stats, "max"):
                    logging.info(f"  {key}: Min/Max normalization")
                    logging.info(f"    Min shape: {list(stats.min.shape)}")
                    logging.info(f"    Max shape: {list(stats.max.shape)}")
                else:
                    logging.info(f"  {key}: {type(stats).__name__} normalization")
        else:
            logging.info(f"Normalizer stats available: ❌")

    except Exception as e:
        logging.error(f"Error analyzing normalizer: {e}")
        import traceback

        traceback.print_exc()

    # Save detailed trainable modules info to file (initial state)
    try:
        output_dir = "./output/lbm_analysis"
        saved_filepath = save_trainable_modules_info(policy, config, output_dir)
        logging.info(f"\n📁 Initial analysis saved to: {saved_filepath}")
        logging.info(f"   File size: {os.path.getsize(saved_filepath)} bytes")
    except Exception as e:
        logging.error(f"Failed to save initial analysis to file: {e}")

    # For testing, fit normalizer with dummy data to avoid unnormalization issues
    logging.info("\n📊 Fitting normalizer with dummy data...")
    dummy_data = {
        "action": torch.randn(100, 20).to(device),  # Some dummy action data for fitting
        "observation_states": torch.randn(100, 34).to(device),  # Some dummy state data
    }

    # Check normalizer before fitting
    logging.info(
        f"Normalizer fitted before: {policy.normalizer.fitted if hasattr(policy.normalizer, 'fitted') else 'Unknown'}"
    )

    policy.normalizer.fit(dummy_data)

    # Check normalizer after fitting
    logging.info(
        f"Normalizer fitted after: {policy.normalizer.fitted if hasattr(policy.normalizer, 'fitted') else 'Unknown'}"
    )

    # Print fitted stats summary
    if hasattr(policy.normalizer, "stats") and policy.normalizer.stats is not None:
        logging.info("✅ Normalizer fitted successfully with stats:")
        for key in policy.normalizer.stats.keys():
            logging.info(f"  - {key}")

        # Print detailed normalizer stats after fitting
        logging.info("\n📊 DETAILED NORMALIZER STATS AFTER FITTING:")
        for key, stats in policy.normalizer.stats.items():
            logging.info(f"\n  📋 {key}:")
            if hasattr(stats, "mean") and hasattr(stats, "std"):
                logging.info(f"    📊 Type: Mean/Std normalization")
                logging.info(f"    📏 Mean shape: {list(stats.mean.shape)}")
                logging.info(f"    📏 Std shape: {list(stats.std.shape)}")
                logging.info(
                    f"    📈 Mean range: [{stats.mean.min().item():.6f}, {stats.mean.max().item():.6f}]"
                )
                logging.info(
                    f"    📉 Std range: [{stats.std.min().item():.6f}, {stats.std.max().item():.6f}]"
                )
                # Show some sample values
                if stats.mean.numel() <= 10:
                    logging.info(f"    📊 Mean values: {stats.mean.cpu().numpy()}")
                    logging.info(f"    📊 Std values: {stats.std.cpu().numpy()}")
                else:
                    logging.info(
                        f"    📊 Mean (first 5): {stats.mean.flatten()[:5].cpu().numpy()}"
                    )
                    logging.info(
                        f"    📊 Std (first 5): {stats.std.flatten()[:5].cpu().numpy()}"
                    )
            elif hasattr(stats, "min") and hasattr(stats, "max"):
                logging.info(f"    📊 Type: Min/Max normalization")
                logging.info(f"    📏 Min shape: {list(stats.min.shape)}")
                logging.info(f"    📏 Max shape: {list(stats.max.shape)}")
                logging.info(
                    f"    📈 Min range: [{stats.min.min().item():.6f}, {stats.min.max().item():.6f}]"
                )
                logging.info(
                    f"    📉 Max range: [{stats.max.min().item():.6f}, {stats.max.max().item():.6f}]"
                )
                # Show some sample values
                if stats.min.numel() <= 10:
                    logging.info(f"    📊 Min values: {stats.min.cpu().numpy()}")
                    logging.info(f"    📊 Max values: {stats.max.cpu().numpy()}")
                else:
                    logging.info(
                        f"    📊 Min (first 5): {stats.min.flatten()[:5].cpu().numpy()}"
                    )
                    logging.info(
                        f"    📊 Max (first 5): {stats.max.flatten()[:5].cpu().numpy()}"
                    )
            else:
                logging.info(f"    📊 Type: {type(stats).__name__} normalization")
                logging.info(f"    📊 Stats object: {stats}")
    else:
        logging.info("⚠️  No normalizer stats found after fitting")
        # Debug: Check what's in the normalizer
        logging.info(
            f"Debug - normalizer hasattr stats: {hasattr(policy.normalizer, 'stats')}"
        )
        if hasattr(policy.normalizer, "stats"):
            logging.info(f"Debug - normalizer.stats: {policy.normalizer.stats}")

        # Check if there are other attributes
        logging.info(
            f"Debug - normalizer attributes: {[attr for attr in dir(policy.normalizer) if not attr.startswith('_')]}"
        )

        # Try to access LinearNormalizer specific attributes
        if hasattr(policy.normalizer, "params_dict"):
            logging.info(
                f"Debug - params_dict keys: {list(policy.normalizer.params_dict.keys())}"
            )
            if policy.normalizer.params_dict:
                logging.info(
                    "✅ Found LinearNormalizer params_dict! Extracting stats..."
                )

                logging.info("\n📊 LINEARNONORMALIZER DETAILED STATS:")
                for key, params in policy.normalizer.params_dict.items():
                    logging.info(f"\n  📋 {key}:")
                    if "scale" in params:
                        logging.info(
                            f"    📊 Scale shape: {list(params['scale'].shape)}"
                        )
                        logging.info(
                            f"    📊 Scale range: [{params['scale'].min().item():.6f}, {params['scale'].max().item():.6f}]"
                        )
                        if params["scale"].numel() <= 10:
                            logging.info(
                                f"    📊 Scale values: {params['scale'].cpu().numpy()}"
                            )
                        else:
                            logging.info(
                                f"    📊 Scale (first 5): {params['scale'].flatten()[:5].cpu().numpy()}"
                            )

                    if "offset" in params:
                        logging.info(
                            f"    📊 Offset shape: {list(params['offset'].shape)}"
                        )
                        logging.info(
                            f"    📊 Offset range: [{params['offset'].min().item():.6f}, {params['offset'].max().item():.6f}]"
                        )
                        if params["offset"].numel() <= 10:
                            logging.info(
                                f"    📊 Offset values: {params['offset'].cpu().numpy()}"
                            )
                        else:
                            logging.info(
                                f"    📊 Offset (first 5): {params['offset'].flatten()[:5].cpu().numpy()}"
                            )

                    if "input_stats" in params:
                        input_stats = params["input_stats"]
                        logging.info(f"    📊 Input Statistics:")
                        for stat_name, stat_value in input_stats.items():
                            logging.info(
                                f"      {stat_name} shape: {list(stat_value.shape)}"
                            )
                            logging.info(
                                f"      {stat_name} range: [{stat_value.min().item():.6f}, {stat_value.max().item():.6f}]"
                            )
                            if stat_value.numel() <= 10:
                                logging.info(
                                    f"      {stat_name} values: {stat_value.cpu().numpy()}"
                                )
                            else:
                                logging.info(
                                    f"      {stat_name} (first 5): {stat_value.flatten()[:5].cpu().numpy()}"
                                )

        # Try other possible attributes
        if hasattr(policy.normalizer, "feature_keys"):
            logging.info(f"Debug - feature_keys: {policy.normalizer.feature_keys}")
        if hasattr(policy.normalizer, "normalizers"):
            logging.info(f"Debug - normalizers: {policy.normalizer.normalizers}")

    # Save updated analysis with fitted normalizer
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fitted_filename = f"lbm_trainable_modules_fitted_{timestamp}.txt"
        fitted_filepath = os.path.join(output_dir, fitted_filename)
        save_trainable_modules_info(policy, config, output_dir)
        logging.info(
            f"📁 Updated analysis (with fitted normalizer) saved to: {fitted_filepath}"
        )
    except Exception as e:
        logging.error(f"Failed to save updated analysis: {e}")

    # Create dummy batch data
    batch_size = 2
    n_obs_steps = 2  # n_obs_steps

    batch = {
        "observation_images_left": torch.randn(batch_size, n_obs_steps, 3, 224, 224).to(
            device
        ),
        "observation_images_right": torch.randn(
            batch_size, n_obs_steps, 3, 224, 224
        ).to(device),
        "head_images": torch.randn(batch_size, n_obs_steps, 3, 224, 224).to(device),
        "chest_images": torch.randn(batch_size, n_obs_steps, 3, 224, 224).to(device),
        "observation_states": torch.randn(batch_size, n_obs_steps, 34).to(device),
        "action": torch.randn(batch_size, 16, 20).to(device),  # chunk_size x action_dim
        "task": ["pick up the cup", "place the cup in the cupboard"],
    }

    logging.info("Testing forward pass...")
    try:
        # Use a copy for training to avoid modifying the original batch
        train_batch = batch.copy()

        # Print batch information
        logging.info("Training batch information:")
        for key, value in train_batch.items():
            if isinstance(value, torch.Tensor):
                logging.info(
                    f"  {key}: shape={value.shape}, dtype={value.dtype}, device={value.device}"
                )
            else:
                logging.info(f"  {key}: type={type(value)}, content={value}")

        # Print model parameters status
        total_params = sum(p.numel() for p in policy.parameters())
        trainable_params = sum(
            p.numel() for p in policy.parameters() if p.requires_grad
        )
        frozen_params = total_params - trainable_params

        logging.info(f"Model parameters summary:")
        logging.info(f"  Total parameters: {total_params:,}")
        logging.info(f"  Trainable parameters: {trainable_params:,}")
        logging.info(f"  Frozen parameters: {frozen_params:,}")
        logging.info(f"  Trainable ratio: {trainable_params / total_params * 100:.2f}%")

        # Forward pass
        logging.info("Starting forward pass...")
        loss, _ = policy(train_batch)

        logging.info(f"Forward pass successful!")
        logging.info(f"  Loss value: {loss.item():.6f}")
        logging.info(f"  Loss requires_grad: {loss.requires_grad}")
        logging.info(f"  Loss device: {loss.device}")

        # Check if gradients are computed
        has_gradients = any(
            p.grad is not None for p in policy.parameters() if p.requires_grad
        )
        logging.info(f"  Gradients computed: {has_gradients}")

        # Test backward pass and gradient computation
        if not has_gradients:
            logging.info("Testing backward pass...")
            policy.zero_grad()  # Clear any existing gradients
            loss.backward()  # Compute gradients

            # Check gradients after backward
            params_with_grad = 0
            total_trainable_params = 0
            max_grad_norm = 0.0

            for name, param in policy.named_parameters():
                if param.requires_grad:
                    total_trainable_params += 1
                    if param.grad is not None:
                        params_with_grad += 1
                        grad_norm = param.grad.norm().item()
                        max_grad_norm = max(max_grad_norm, grad_norm)
                        if grad_norm == 0:
                            logging.warning(f"    Zero gradient for: {name}")
                    else:
                        logging.warning(f"    No gradient for: {name}")

            logging.info(f"  Backward pass results:")
            logging.info(
                f"    Parameters with gradients: {params_with_grad}/{total_trainable_params}"
            )
            logging.info(f"    Max gradient norm: {max_grad_norm:.6f}")

            if params_with_grad == total_trainable_params:
                logging.info("  ✅ All trainable parameters have gradients!")
            else:
                logging.warning(
                    f"  ⚠️  {total_trainable_params - params_with_grad} parameters missing gradients!"
                )

    except Exception as e:
        logging.error(f"Forward pass failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    logging.info("Testing inference with language instructions...")
    try:
        # Set model to eval mode for inference
        policy.eval()

        # Remove action for inference but keep language instructions
        start_time = time.time()
        inference_batch = {k: v for k, v in batch.items() if k != "action"}

        # Use torch.no_grad() for inference speedup
        with torch.no_grad():
            result = policy.predict_action(inference_batch)

        inference_time = time.time() - start_time
        logging.info(
            f"Inference with instructions successful! Action shape: {result.action.shape}"
        )
        logging.info(f"Inference time: {inference_time:.4f} seconds")

        # Calculate throughput
        throughput = batch_size / inference_time
        logging.info(f"Throughput: {throughput:.2f} samples/second")
    except Exception as e:
        logging.error(f"Inference with instructions failed: {e}")
        return False

    # Test optimizer parameter grouping
    logging.info("Testing optimizer parameter grouping...")
    try:
        param_groups = policy.get_optim_params()
        logging.info(
            f"✅ Parameter grouping successful! Created {len(param_groups)} groups"
        )

        # Print group summary
        for i, group in enumerate(param_groups):
            logging.info(
                f"Group {i}: {len(group['params'])} parameters, weight_decay={group['weight_decay']}"
            )
            if "lr" in group:
                logging.info(f"  Custom LR: {group['lr']}")

    except Exception as e:
        logging.error(f"❌ Parameter grouping failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    logging.info("All tests passed!")
    return True


if __name__ == "__main__":
    test_lbm_policy()
