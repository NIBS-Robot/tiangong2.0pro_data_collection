'''
@brief: 
    - Strategies for deploying Astrabot
    - Supports multiple strategy types, including ResNetUnetRollout and VitDitRollout
    - Supports TensorRT inference
    - Supports multiple device types, including CPU and GPU
@author: yanjun.wang@quantgroup.com
@date: 2025-06-11
'''



import yaml
import time
import dill
import hydra
import atexit
import logging

import torch
import numpy as np
from pathlib import Path

import tensorrt as trt
import pycuda.driver as cuda
from contextlib import contextmanager

import torchvision.transforms.v2 as v2
from typing import Dict, List, Tuple, Optional, Any, Union

from robot_common.utils.transform_util import Transform
from robot_common.constants import OBS_PREFIX, PROMPT_PREFIX, ACTION
from robot_policy_deploy.deploy_configs import DeployPipelineConfig
from robot_policy_deploy.common.policy.deploy_policy import DeployPolicyWrapper

# from robot_learning.policy.modules.normalize.normalizer import LinearNormalizer
# from robot_learning.robot.evt.evt_task_configs import EVT1CArmTaskConfig


class AstrabotRollout(object):
    def __init__(self, cfg):
        self.ckpt_path = cfg["weight_path"]
        self.sensor_config = cfg["shape_meta"]
        self.device = cfg["device"]
        self.policy_type = cfg["policy_type"]


    def setup(self):
        print(f"[AstrabotRollout] Setting up policy: {self.policy_type}...")
        if self.policy_type == "AstrabotResnetUnetRollout":
            sensor_shape_meta = yaml.safe_load(open(self.sensor_config, "r"))["features"]
            self.policy = AstrabotResnetUnetRollout(self.ckpt_path, sensor_shape_meta, self.device)
        elif self.policy_type == "AstrabotVitDitRollout":
            self.policy = AstrabotVitDitRollout(self.ckpt_path)
        else:
            print(f"[AstrabotRollout] Invalid policy type: {self.policy_type}")
            raise ValueError(f"Invalid policy type: {self.policy_type}")
        try:
            self.policy.setup()
        except Exception as e:
            print(f"[AstrabotRollout] Error setting up policy: {e}")
            raise e


    def process(self, obs_dict, priority=None):
        return self.policy.process(obs_dict)


class AstrabotPolicyManager(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.models = []

    def setup(self):
        print(f"[astrabot_policy_manager]: Setting up ....")
        try:
            models_config = sorted(self.cfg, key=lambda x: x["priority"])
            for model_config in models_config:
                device = model_config["device"]
                print(f"[astrabot_policy_manager]: Loading model '{model_config['name']}' on device {device}")
                model = AstrabotRollout(model_config)
                model.setup()
                self.models.append({
                    "model": model,
                    "device": device,
                    "priority": model_config["priority"]
                })
        except Exception as e:
            print(f"[astrabot_policy_manager]: Error setting up: {e}")
            raise e
        print(f"[astrabot_policy_manager]: Setup completely done ....")


    def process(self, obs_dict, priority=0):
        task_model = None
        for model in self.models:
            if model.get("priority", 0) == priority:
                task_model = model
                break
        if task_model is None:
            print(f"[astrabot_policy_manager]: No model found with priority {priority}")
            return None

        return task_model["model"].process(obs_dict)


    def release(self):
        self.models = None


class AstrabotResnetUnetRollout(object):
    def __init__(self, ckpt_path, sensor_shape_meta, device="cuda"):
        self.ckpt_path = ckpt_path
        self.cfg = None
        self.obs_shape_meta = None
        self.n_obs_steps = None
        self.n_action_steps = None
        self.action_relative_to_pose = None
        self.abs_action = None
        self.policy = None
        self.sensor_shape_meta = sensor_shape_meta
        self.device = torch.device(device)
        self.image_preprocessor = v2.Compose(
            [
                v2.CenterCrop(size=(432, 576)),  # Ratio 0.9 from 480x640
                v2.Resize(
                    size=(224, 224),
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True,
                ),
            ]
        )

    def setup(self,output_dir="./"):
        self.reset()
        print(f"[AstrabotRestUnetRollout] loading policy from {self.ckpt_path}...")

        payload = torch.load(open(self.ckpt_path, 'rb'), pickle_module=dill)
        self.cfg = payload['cfg']
        cls = hydra.utils.get_class(self.cfg._target_)
        shape_meta = self.cfg.shape_meta
        self.obs_shape_meta = {
            key: attr for key, attr in shape_meta.items() if key.startswith(OBS_PREFIX)
        }
        workspace = cls(self.cfg, output_dir=output_dir)
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)

        self.policy = workspace.model
        if self.cfg.training.use_ema:
            self.policy = workspace.ema_model

        self.policy.to(self.device)
        self.policy.eval()
        self.n_obs_steps = self.cfg.n_obs_steps
        self.n_action_steps = self.cfg.n_action_steps
        self.action_relative_to_pose = self.cfg.task.shape_meta.action.relative_to_pose
        self.abs_action = self.action_relative_to_pose is None
        print(f"[AstrabotRestUnetRollout] model loaded successfully ...")

    def reset(self):
        self.cfg = None
        self.policy = None
        self.obs_shape_meta = None
        self.n_obs_steps = None
        self.n_action_steps = None
        self.action_relative_to_pose = None
        self.abs_action = None

    @torch.no_grad()
    def process(self, obs_dict):
        if not self.abs_action:
            parent_pose_tf = []
            for pose_key in self.action_relative_to_pose:
                parent_pose_tf.append(
                    Transform.from_rep(
                        obs_dict[pose_key][-9:],
                        from_rep="rotation_6d",
                    )
                )
        obs_dict = self._preprocess(obs_dict)
        result = self.policy.predict_action(obs_dict)
        start = self.n_obs_steps - 1
        end = self.n_obs_steps - 1 + self.n_action_steps
        action_pred = result["action_pred"][0, start:end].detach().to("cpu")
        
        action_pred = self._postprocess(action_pred, parent_pose_tf)
        return action_pred

    def _preprocess(self, obs_dict):
        processed_obs_dict = {}
        for key, attr in self.obs_shape_meta.items():
            this_sensor_shape = self.sensor_shape_meta[key]["shape"]
            data_np = obs_dict[key].reshape(self.n_obs_steps, *this_sensor_shape)
            if attr.get("dtype") == "video":
                data_tensor = (
                    torch.tensor(data_np)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .to(torch.float32) / 255.0
                )
                data_tensor = self.image_preprocessor(data_tensor)
            elif "pose" in key:
                data_tensor = torch.tensor(data_np).to(torch.float32)
            else:
                data_tensor = torch.tensor(data_np).to(torch.float32)
            processed_obs_dict[key] = data_tensor.unsqueeze(0).to(self.device)
        return processed_obs_dict

    def _postprocess(self, action_pred, parent_pose_tf):
        assert action_pred.shape[-1] == 20, \
            f"Output dimension error: expected 20, actual: {action_pred.shape[-1]}"

        action_pred_left = action_pred[..., :10]
        action_pred_right = action_pred[..., 10:]
        relative_pose_left = Transform.from_rep(action_pred_left[..., :9], from_rep="rotation_6d")
        relative_pose_right = Transform.from_rep(action_pred_right[..., :9], from_rep="rotation_6d")
        abs_pose_left = relative_pose_left.to_absolute(parent_pose_tf[0])
        target_pose_left = abs_pose_left.to_rep(
            "euler", seq="ZYX", degrees=False, euler_in_rpy=True
        )
        abs_pose_right = relative_pose_right.to_absolute(parent_pose_tf[1])
        target_pose_right = abs_pose_right.to_rep(
            "euler", seq="ZYX", degrees=False, euler_in_rpy=True
        )

        action_pred_euler = np.hstack(
            [
                target_pose_left,
                action_pred_left[..., -1:],
                target_pose_right,
                action_pred_right[..., -1:],
            ]
        )
        assert action_pred_euler.shape == (self.n_action_steps, 14)
        return action_pred_euler


class AstrabotVitDitRollout(object):
    def __init__(self, ckpt_path=None, n_action_steps=8, device="cuda"):
        self.ckpt_path = ckpt_path
        self.cfg = DeployPipelineConfig(
            pretrained_policy_path=self.ckpt_path,
            n_action_steps=n_action_steps,
            device=device)

    def setup(self):
        print(f"[AstrabotVitDitRollout] loading policy from {self.ckpt_path}...")
        self.policy = DeployPolicyWrapper(self.cfg)
        print(f"[AstrabotVitDitRollout] model loaded successfully ...")


    def process(self, batch):
        action_pred = self.policy.predict_action(batch)
        return action_pred


class AstrabotVitDitTensortRollout:
    def __init__(self, 
                 trt_path: str,
                 normalizer_path: str,
                 sensor_shape_meta: Dict[str, Any],
                 device: Union[str, int] = "cuda:0",
                 n_obs_steps: int = 2,
                 n_action_steps: int = 8,
                 action_horizon: int = 32,
                 action_dim: int = 20):

        self.trt_path = Path(trt_path)
        self.normalizer_path = Path(normalizer_path)
        self.sensor_shape_meta = sensor_shape_meta

        self.device_id = self._parse_device(device)

        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.action_horizon = action_horizon
        self.action_dim = action_dim

        start_idx = self.n_obs_steps - 1
        end_idx = start_idx + self.n_action_steps
        self.action_exec_slice = slice(start_idx, end_idx)

        self.is_initialized = False
        self.cuda_context = None
        self.cuda_device = None
        self.stream = None

        self.trt_engine = None
        self.trt_context = None
        self.inputs = []
        self.outputs = []
        self.bindings = []

        self.normalizer = None
        self.task_config = None

        self.logger = self._setup_logger()

        atexit.register(self._emergency_cleanup)


    def _parse_device(self, device: Union[str, int]) -> int:
        if isinstance(device, int):
            return device
        elif isinstance(device, str):
            if device.startswith("cuda:"):
                return int(device.split(":")[-1])
            elif device == "cuda":
                return 0
            else:
                try:
                    return int(device)
                except ValueError:
                    raise ValueError(f"Invalid device format: {type(device)}")
        else:
            raise ValueError(f"Invalid device format: {type(device)}")


    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '[%(name)s] %(levelname)s: %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger


    def setup(self) -> bool:
        try:
            self.logger.info(f"Starting to setup inference engine - TRT path: {self.trt_path}")

            self._init_cuda_context()

            with self._cuda_context():
                self._load_trt_engine()

            self._load_normalizer()

            self._init_task_config()

            self.is_initialized = True
            self.logger.info("Inference engine setup completed")
            return True

        except Exception as e:
            self.logger.error(f"Setup failed: {e}")
            self.cleanup()
            return False


    def _init_cuda_context(self):
        try:
            cuda.init()
            device_count = cuda.Device.count()

            if device_count == 0:
                raise RuntimeError("No CUDA device found")

            if self.device_id >= device_count:
                raise RuntimeError(f"Device ID {self.device_id} out of range, available devices: {device_count}")

            self.cuda_device = cuda.Device(self.device_id)
            self.cuda_context = self.cuda_device.make_context()

            self.logger.info(f"CUDA context created - device: {self.device_id}")
            self.logger.info(f"Device name: {self.cuda_device.name()}")
            self.logger.info(f"Device memory: {self.cuda_device.total_memory() // 1024**2} MB")

        except Exception as e:
            raise RuntimeError(f"CUDA context initialization failed: {e}")


    def _load_normalizer(self):
        try:
            if not self.normalizer_path.exists():
                raise FileNotFoundError(f"Normalizer file not found: {self.normalizer_path}")

            self.normalizer = LinearNormalizer()
            state_dict = torch.load(self.normalizer_path, map_location='cpu')
            self.normalizer.load_state_dict(state_dict)

            self.logger.info(f"Normalizer loaded successfully: {self.normalizer_path}")

        except Exception as e:
            raise RuntimeError(f"Normalizer loading failed: {e}")


    def _init_task_config(self):
        try:
            self.task_config = EVT1CArmTaskConfig()
            self.logger.info("Task configuration initialized successfully")
        except Exception as e:
            self.logger.error(f"Task configuration initialization failed: {e}")
            raise


    def _load_trt_engine(self):
        try:
            if not self.trt_path.exists():
                raise FileNotFoundError(f"TensorRT engine file not found: {self.trt_path}")

            self.inputs, self.outputs, self.bindings = [], [], []

            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)

            with open(self.trt_path, "rb") as f:
                engine_data = f.read()

            self.trt_engine = runtime.deserialize_cuda_engine(engine_data)
            if self.trt_engine is None:
                raise RuntimeError("Failed to deserialize TensorRT engine")

            self.trt_context = self.trt_engine.create_execution_context()
            if self.trt_context is None:
                raise RuntimeError("Failed to create TensorRT execution context")

            self.stream = cuda.Stream()

            self._allocate_memory()

            self.logger.info("TensorRT engine loaded successfully")

        except Exception as e:
            raise RuntimeError(f"TensorRT engine loading failed: {e}")


    def _allocate_memory(self):
        for i in range(self.trt_engine.num_io_tensors):
            name = self.trt_engine.get_tensor_name(i)
            dtype = trt.nptype(self.trt_engine.get_tensor_dtype(name))
            shape = self.trt_context.get_tensor_shape(name)
            size = trt.volume(shape)

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))

            if self.trt_engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append((host_mem, device_mem, name))
                self.logger.debug(f"Input tensor: {name}, shape: {shape}")
            else:
                self.outputs.append((host_mem, device_mem, name))
                self.logger.debug(f"Output tensor: {name}, shape: {shape}")


    @contextmanager
    def _cuda_context(self):
        if self.cuda_context:
            self.cuda_context.push()
        try:
            yield
        finally:
            if self.cuda_context:
                try:
                    self.cuda_context.pop()
                except:
                    pass


    def process(self, batch: Dict[str, Any]) -> np.ndarray:
        """
        Process input batch and return action prediction

        Args:
            batch: input data batch

        Returns:
            np.ndarray: action prediction result, shape is (n_action_steps, 16)
        """
        if not self.is_initialized:
            raise RuntimeError("Inference engine not initialized, please call setup() first")

        try:
            batch = self._preprocess(batch)
            parent_pose_tf = self._extract_parent_poses(batch)
            batch = self._apply_data_transforms(batch)
            action_pred = self._predict_action(batch)
            action_exec = action_pred[0, self.action_exec_slice, ...].detach().cpu().numpy()
            final_action = self._postprocess(action_exec, parent_pose_tf)

            return final_action

        except Exception as e:
            self.logger.error(f"Processing failed: {e}")
            raise


    def _preprocess(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Preprocess input data

        Args:
            batch: original input data

        Returns:
            Dict[str, torch.Tensor]: processed input data
        """
        processed_batch = {}

        for key, value in batch.items():
            if key not in self.sensor_shape_meta:
                self.logger.warning(f"Unknown sensor key: {key}")
                continue

            sensor_shape = self.sensor_shape_meta[key]["shape"]
            sensor_dtype = self.sensor_shape_meta[key]["dtype"]

            value = value.reshape(self.n_obs_steps, *sensor_shape)

            if sensor_dtype in ["video", "image", "visual"]:
                processed_batch[key] = (
                    torch.tensor(value, dtype=torch.float32)
                    .reshape(1, self.n_obs_steps, *sensor_shape)
                    .permute(0, 1, 4, 2, 3) / 255.0
                )
            else:
                processed_batch[key] = torch.tensor(value).reshape( 1, self.n_obs_steps, *sensor_shape)

        return processed_batch


    def _extract_parent_poses(self, batch: Dict[str, torch.Tensor]) -> List[Transform]:
        """
        Extract parent coordinate system pose

        Args:
            batch: processed input data

        Returns:
            List[Transform]: current pose of left and right end effectors
        """
        try:
            # Extract current pose of left and right end effectors
            pose_left_tf = Transform.from_rep(
                batch["observation_states_ee_pose_left"][0, -1, ...],
                from_rep="rotation_6d",
            )
            pose_right_tf = Transform.from_rep(
                batch["observation_states_ee_pose_right"][0, -1, ...],
                from_rep="rotation_6d",
            )

            return [pose_left_tf, pose_right_tf]

        except Exception as e:
            self.logger.error(f"Extract parent coordinate system pose failed: {e}")
            raise


    def _apply_data_transforms(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Apply data transformations

        Args:
            batch: processed input data

        Returns:
            Dict[str, torch.Tensor]: transformed data
        """
        try:
            batch = self.task_config.data_transform.dataset_postprocessor(batch, eval_mode=True)
            batch = self.task_config.data_transform.model_preprocessor(batch, eval_mode=True)
            return batch

        except Exception as e:
            self.logger.error(f"Data transformation failed: {e}")
            raise


    def _predict_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Predict action

        Args:
            batch: processed input data

        Returns:
            torch.Tensor: predicted action
        """
        try:
            normalized_batch = self.normalizer.normalize(batch)
            start_time = time.time()
            with self._cuda_context():
                action_pred = self._trt_inference(normalized_batch)
            inference_time = time.time() - start_time
            self.logger.debug(f"Inference time: {inference_time:.4f}s")
            action = self.normalizer[ACTION].unnormalize(action_pred)

            return action

        except Exception as e:
            self.logger.error(f"Action prediction failed: {e}")
            raise


    def _trt_inference(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Execute TensorRT inference

        Args:
            batch: normalized input data

        Returns:
            torch.Tensor: inference result
        """
        try:
            batch_items = list(batch.items())
            for i, (key, value) in enumerate(batch_items):
                if i < len(self.inputs):
                    np.copyto(self.inputs[i][0], value.numpy().ravel())

            noise = torch.randn(
                size=(1, self.action_horizon, self.action_dim),
                dtype=batch_items[0][1].dtype
            )
            np.copyto(self.inputs[-1][0], noise.ravel())

            # Host to Device
            for host_mem, device_mem, _ in self.inputs:
                cuda.memcpy_htod_async(device_mem, host_mem, self.stream)

            for host_mem, device_mem, name in self.inputs:
                self.trt_context.set_tensor_address(name, device_mem)
            for host_mem, device_mem, name in self.outputs:
                self.trt_context.set_tensor_address(name, device_mem)

            success = self.trt_context.execute_async_v3(self.stream.handle)
            if not success:
                raise RuntimeError("TensorRT inference execution failed ...")

            for host_mem, device_mem, _ in self.outputs:
                cuda.memcpy_dtoh_async(host_mem, device_mem, self.stream)

            self.stream.synchronize()

            output_tensor = torch.from_numpy(self.outputs[0][0].reshape((1, self.action_horizon, self.action_dim)))

            return output_tensor

        except Exception as e:
            self.logger.error(f"TensorRT inference failed: {e}")
            raise


    def _postprocess(self, action_pred: np.ndarray, parent_pose_tf: List[Transform]) -> np.ndarray:
        """
        Post-processing action prediction

        Args:
            action_pred: predicted action, shape is (n_action_steps, 20)
            parent_pose_tf: parent coordinate system pose list

        Returns:
            np.ndarray: post-processing action, shape is (n_action_steps, 16)
        """
        try:
            if action_pred.shape[-1] != self.action_dim:
                raise ValueError(f"Output dimension error: expected {self.action_dim}, actual: {action_pred.shape[-1]}")

            action_pred_left = action_pred[..., :10]
            action_pred_right = action_pred[..., 10:]

            relative_pose_left = Transform.from_rep(
                action_pred_left[..., :9], from_rep="rotation_6d"
            )
            abs_pose_left = relative_pose_left.to_absolute(parent_pose_tf[0])
            target_pose_left = abs_pose_left.to_rep("quat")

            relative_pose_right = Transform.from_rep(
                action_pred_right[..., :9], from_rep="rotation_6d"
            )
            abs_pose_right = relative_pose_right.to_absolute(parent_pose_tf[1])
            target_pose_right = abs_pose_right.to_rep("quat")

            final_action = np.hstack([
                target_pose_left,
                action_pred_left[..., -1:],
                target_pose_right,
                action_pred_right[..., -1:],
            ])

            expected_shape = (self.n_action_steps, 16)
            if final_action.shape != expected_shape:
                raise ValueError(f"Final action shape error: expected {expected_shape}, actual {final_action.shape}")

            return final_action

        except Exception as e:
            self.logger.error(f"Post-processing failed: {e}")
            raise


    def _emergency_cleanup(self):
        try:
            if hasattr(self, 'cuda_context') and self.cuda_context:
                while True:
                    try:
                        self.cuda_context.pop()
                    except:
                        break
                try:
                    self.cuda_context.detach()
                except:
                    pass
        except:
            pass


    def cleanup(self):
        try:
            if self.cuda_context:
                with self._cuda_context():
                    for _, device_mem, _ in self.inputs + self.outputs:
                        try:
                            device_mem.free()
                        except:
                            pass

                    if self.stream:
                        try:
                            del self.stream
                        except:
                            pass
                        self.stream = None

            if self.trt_context:
                try:
                    del self.trt_context
                except:
                    pass
                self.trt_context = None

            if self.trt_engine:
                try:
                    del self.trt_engine
                except:
                    pass
                self.trt_engine = None

            if self.cuda_context:
                try:
                    while True:
                        try:
                            self.cuda_context.pop()
                        except:
                            break
                    self.cuda_context.detach()
                except:
                    pass
                self.cuda_context = None

            self.inputs.clear()
            self.outputs.clear()
            self.bindings.clear()

            self.is_initialized = False
            self.logger.info("Resource cleanup completed")

        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.cleanup()

    def __del__(self):
        """Destructor"""
        try:
            self.cleanup()
        except:
            pass



class AstrabotVitDitOnnxTensortRollout:
    def __init__(self, 
                 onnx_path: str,
                 trt_path: str,
                 normalizer_path: str,
                 sensor_shape_meta: Dict[str, Any],
                 obs_images = ["observation_images_chest", "observation_images_head", "observation_images_left_wrist", "observation_images_right_wrist"],
                 device: Union[str, int] = "cuda:0",
                 n_obs_steps: int = 2,
                 n_action_steps: int = 8,
                 action_horizon: int = 32,
                 action_dim: int = 20):

        self.vit_onnx_path = Path(onnx_path)
        self.dit_trt_path = Path(trt_path)
        self.normalizer_path = Path(normalizer_path)
        self.sensor_shape_meta = sensor_shape_meta
        self.obs_images = obs_images

        self.device_id = self._parse_device(device)

        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.action_horizon = action_horizon
        self.action_dim = action_dim

        start_idx = self.n_obs_steps - 1
        end_idx = start_idx + self.n_action_steps
        self.action_exec_slice = slice(start_idx, end_idx)

        self.is_initialized = False
        self.cuda_context = None
        self.cuda_device = None
        self.stream = None

        self.ort_session = None
        self.trt_engine = None
        self.trt_context = None
        self.inputs = []
        self.outputs = []
        self.bindings = []

        self.normalizer = None
        self.task_config = None

        self.logger = self._setup_logger()

        atexit.register(self._emergency_cleanup)


    def _parse_device(self, device: Union[str, int]) -> int:
        if isinstance(device, int):
            return device
        elif isinstance(device, str):
            if device.startswith("cuda:"):
                return int(device.split(":")[-1])
            elif device == "cuda":
                return 0
            else:
                try:
                    return int(device)
                except ValueError:
                    raise ValueError(f"Invalid device format: {type(device)}")
        else:
            raise ValueError(f"Invalid device format: {type(device)}")


    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '[%(name)s] %(levelname)s: %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger


    def setup(self) -> bool:
        try:
            self.logger.info(f"Starting to setup inference engine - TRT path: {self.dit_trt_path}")

            self._init_cuda_context()

            with self._cuda_context():
                self._load_onnx_model()
                self._load_trt_engine()

            self._load_normalizer()

            self._init_task_config()

            self.is_initialized = True
            self.logger.info("Inference engine setup completed")
            return True

        except Exception as e:
            self.logger.error(f"Setup failed: {e}")
            self.cleanup()
            return False


    def _init_cuda_context(self):
        try:
            cuda.init()
            device_count = cuda.Device.count()

            if device_count == 0:
                raise RuntimeError("No CUDA device found")

            if self.device_id >= device_count:
                raise RuntimeError(f"Device ID {self.device_id} out of range, available devices: {device_count}")

            self.cuda_device = cuda.Device(self.device_id)
            self.cuda_context = self.cuda_device.make_context()

            self.logger.info(f"CUDA context created - device: {self.device_id}")
            self.logger.info(f"Device name: {self.cuda_device.name()}")
            self.logger.info(f"Device memory: {self.cuda_device.total_memory() // 1024**2} MB")

        except Exception as e:
            raise RuntimeError(f"CUDA context initialization failed: {e}")


    def _load_normalizer(self):
        try:
            if not self.normalizer_path.exists():
                raise FileNotFoundError(f"Normalizer file not found: {self.normalizer_path}")

            self.normalizer = LinearNormalizer()
            state_dict = torch.load(self.normalizer_path, map_location='cpu')
            self.normalizer.load_state_dict(state_dict)

            self.logger.info(f"Normalizer loaded successfully: {self.normalizer_path}")

        except Exception as e:
            raise RuntimeError(f"Normalizer loading failed: {e}")


    def _init_task_config(self):
        try:
            self.task_config = EVT1CArmTaskConfig()
            self.logger.info("Task configuration initialized successfully")
        except Exception as e:
            self.logger.error(f"Task configuration initialization failed: {e}")
            raise

    def _load_onnx_model(self):
        try:
            if not self.vit_onnx_path.exists():
                raise FileNotFoundError(f"TensorRT engine file not found: {self.vit_onnx_path}")
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.ort_session = ort.InferenceSession(self.vit_onnx_path, providers=providers)
            self.logger.info("Vit Onnx model loaded successfully")
            
        except Exception as e:
            raise RuntimeError(f"Vit Onnx model loading failed: {e}")
    
    
    def _load_trt_engine(self):
        try:
            if not self.dit_trt_path.exists():
                raise FileNotFoundError(f"TensorRT engine file not found: {self.dit_trt_path}")

            self.inputs, self.outputs, self.bindings = [], [], []

            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)

            with open(self.dit_trt_path, "rb") as f:
                engine_data = f.read()

            self.trt_engine = runtime.deserialize_cuda_engine(engine_data)
            if self.trt_engine is None:
                raise RuntimeError("Failed to deserialize TensorRT engine")

            self.trt_context = self.trt_engine.create_execution_context()
            if self.trt_context is None:
                raise RuntimeError("Failed to create TensorRT execution context")

            self.stream = cuda.Stream()

            self._allocate_memory()

            self.logger.info("TensorRT engine loaded successfully")

        except Exception as e:
            raise RuntimeError(f"TensorRT engine loading failed: {e}")


    def _allocate_memory(self):
        for i in range(self.trt_engine.num_io_tensors):
            name = self.trt_engine.get_tensor_name(i)
            dtype = trt.nptype(self.trt_engine.get_tensor_dtype(name))
            shape = self.trt_context.get_tensor_shape(name)
            size = trt.volume(shape)

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))

            if self.trt_engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append((host_mem, device_mem, name))
                self.logger.debug(f"Input tensor: {name}, shape: {shape}")
            else:
                self.outputs.append((host_mem, device_mem, name))
                self.logger.debug(f"Output tensor: {name}, shape: {shape}")


    @contextmanager
    def _cuda_context(self):
        if self.cuda_context:
            self.cuda_context.push()
        try:
            yield
        finally:
            if self.cuda_context:
                try:
                    self.cuda_context.pop()
                except:
                    pass


    def process(self, batch: Dict[str, Any]) -> np.ndarray:
        """
        Process input batch and return action prediction

        Args:
            batch: input data batch

        Returns:
            np.ndarray: action prediction result, shape is (n_action_steps, 16)
        """
        if not self.is_initialized:
            raise RuntimeError("Inference engine not initialized, please call setup() first")

        try:
            batch = self._preprocess(batch)
            parent_pose_tf = self._extract_parent_poses(batch)
            batch = self._apply_data_transforms(batch)
            action_pred = self._predict_action(batch)
            action_exec = action_pred[0, self.action_exec_slice, ...].detach().cpu().numpy()
            final_action = self._postprocess(action_exec, parent_pose_tf)

            return final_action

        except Exception as e:
            self.logger.error(f"Processing failed: {e}")
            raise


    def _preprocess(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Preprocess input data

        Args:
            batch: original input data

        Returns:
            Dict[str, torch.Tensor]: processed input data
        """
        processed_batch = {}

        for key, value in batch.items():
            if key not in self.sensor_shape_meta:
                self.logger.warning(f"Unknown sensor key: {key}")
                continue

            sensor_shape = self.sensor_shape_meta[key]["shape"]
            sensor_dtype = self.sensor_shape_meta[key]["dtype"]

            value = value.reshape(self.n_obs_steps, *sensor_shape)

            if sensor_dtype in ["video", "image", "visual"]:
                processed_batch[key] = (
                    torch.tensor(value, dtype=torch.float32)
                    .reshape(1, self.n_obs_steps, *sensor_shape)
                    .permute(0, 1, 4, 2, 3) / 255.0
                )
            else:
                processed_batch[key] = torch.tensor(value).reshape( 1, self.n_obs_steps, *sensor_shape)

        return processed_batch


    def _extract_parent_poses(self, batch: Dict[str, torch.Tensor]) -> List[Transform]:
        """
        Extract parent coordinate system pose

        Args:
            batch: processed input data

        Returns:
            List[Transform]: current pose of left and right end effectors
        """
        try:
            # Extract current pose of left and right end effectors
            pose_left_tf = Transform.from_rep(
                batch["observation_states_ee_pose_left"][0, -1, ...],
                from_rep="rotation_6d",
            )
            pose_right_tf = Transform.from_rep(
                batch["observation_states_ee_pose_right"][0, -1, ...],
                from_rep="rotation_6d",
            )

            return [pose_left_tf, pose_right_tf]

        except Exception as e:
            self.logger.error(f"Extract parent coordinate system pose failed: {e}")
            raise


    def _apply_data_transforms(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Apply data transformations

        Args:
            batch: processed input data

        Returns:
            Dict[str, torch.Tensor]: transformed data
        """
        try:
            batch = self.task_config.data_transform.dataset_postprocessor(batch, eval_mode=True)
            batch = self.task_config.data_transform.model_preprocessor(batch, eval_mode=True)
            return batch

        except Exception as e:
            self.logger.error(f"Data transformation failed: {e}")
            raise


    def _predict_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Predict action

        Args:
            batch: processed input data

        Returns:
            torch.Tensor: predicted action
        """
        
        try:
            normalized_batch = self.normalizer.normalize(batch)
            start_time = time.time()
            with self._cuda_context():
                vision_embeds = self._onnx_inference(normalized_batch)
                new_normalized_batch = self._update_normalized_batch(normalized_batch, vision_embeds)
                action_pred = self._trt_inference(new_normalized_batch)
            inference_time = time.time() - start_time
            self.logger.debug(f"Inference time: {inference_time:.4f}s")
            action = self.normalizer[ACTION].unnormalize(action_pred)

            return action

        except Exception as e:
            self.logger.error(f"Action prediction failed: {e}")
            raise

    def _onnx_inference(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Execute ONNX inference

        Args:
            batch: normalized input data

        Returns:
            torch.Tensor: onnx inference result
        """
        try:
            # onnx input is numpy, out put is list([numpy]). both in cpu
            onnx_outputs = self.ort_session.run(
                None,
                {
                    self.obs_images[0]: batch[self.obs_images[0]].to("cpu").numpy(),
                    self.obs_images[1]: batch[self.obs_images[1]].to("cpu").numpy(),
                    self.obs_images[2]: batch[self.obs_images[2]].to("cpu").numpy(),
                    self.obs_images[3]: batch[self.obs_images[3]].to("cpu").numpy()
                }
            )
            vision_embeds = torch.from_numpy(onnx_outputs[0])
            return vision_embeds
        except Exception as e:
            self.logger.error(f"Onnx inference failed: {e}")
            raise
        
    def _update_normalized_batch(self, batch: Dict[str, torch.Tensor], vision_embeds: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Execute update normalized batch
        Args:
            batch: normalized input data
            vision_embeds: vision embeds
        Returns:
            [str, torch.Tensor]: new batch
        """
        try:
            # onnx input is numpy, out put is list([numpy]). both in cpu
            new_batch = {"vision_embeds": vision_embeds}
            for key, value in batch.items():
                if key in self.obs_images:
                    continue
                new_batch[key] = value
            return new_batch
        except Exception as e:
            self.logger.error(f"update normalized batch failed: {e}")
            raise
        
    def _trt_inference(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Execute TensorRT inference

        Args:
            batch: normalized input data

        Returns:
            torch.Tensor: inference result
        """
        try:
            batch_items = list(batch.items())
            for i, (key, value) in enumerate(batch_items):
                if i < len(self.inputs):
                    np.copyto(self.inputs[i][0], value.numpy().ravel())

            noise = torch.randn(
                size=(1, self.action_horizon, self.action_dim),
                dtype=batch_items[0][1].dtype
            )
            np.copyto(self.inputs[-1][0], noise.ravel())

            # Host to Device
            for host_mem, device_mem, _ in self.inputs:
                cuda.memcpy_htod_async(device_mem, host_mem, self.stream)

            for host_mem, device_mem, name in self.inputs:
                self.trt_context.set_tensor_address(name, device_mem)
            for host_mem, device_mem, name in self.outputs:
                self.trt_context.set_tensor_address(name, device_mem)

            success = self.trt_context.execute_async_v3(self.stream.handle)
            if not success:
                raise RuntimeError("TensorRT inference execution failed ...")

            for host_mem, device_mem, _ in self.outputs:
                cuda.memcpy_dtoh_async(host_mem, device_mem, self.stream)

            self.stream.synchronize()

            output_tensor = torch.from_numpy(self.outputs[0][0].reshape((1, self.action_horizon, self.action_dim)))

            return output_tensor

        except Exception as e:
            self.logger.error(f"TensorRT inference failed: {e}")
            raise


    def _postprocess(self, action_pred: np.ndarray, parent_pose_tf: List[Transform]) -> np.ndarray:
        """
        Post-processing action prediction

        Args:
            action_pred: predicted action, shape is (n_action_steps, 20)
            parent_pose_tf: parent coordinate system pose list

        Returns:
            np.ndarray: post-processing action, shape is (n_action_steps, 16)
        """
        try:
            if action_pred.shape[-1] != self.action_dim:
                raise ValueError(f"Output dimension error: expected {self.action_dim}, actual: {action_pred.shape[-1]}")

            action_pred_left = action_pred[..., :10]
            action_pred_right = action_pred[..., 10:]

            relative_pose_left = Transform.from_rep(
                action_pred_left[..., :9], from_rep="rotation_6d"
            )
            abs_pose_left = relative_pose_left.to_absolute(parent_pose_tf[0])
            target_pose_left = abs_pose_left.to_rep("quat")

            relative_pose_right = Transform.from_rep(
                action_pred_right[..., :9], from_rep="rotation_6d"
            )
            abs_pose_right = relative_pose_right.to_absolute(parent_pose_tf[1])
            target_pose_right = abs_pose_right.to_rep("quat")

            final_action = np.hstack([
                target_pose_left,
                action_pred_left[..., -1:],
                target_pose_right,
                action_pred_right[..., -1:],
            ])

            expected_shape = (self.n_action_steps, 16)
            if final_action.shape != expected_shape:
                raise ValueError(f"Final action shape error: expected {expected_shape}, actual {final_action.shape}")

            return final_action

        except Exception as e:
            self.logger.error(f"Post-processing failed: {e}")
            raise


    def _emergency_cleanup(self):
        try:
            if hasattr(self, 'cuda_context') and self.cuda_context:
                while True:
                    try:
                        self.cuda_context.pop()
                    except:
                        break
                try:
                    self.cuda_context.detach()
                except:
                    pass
        except:
            pass


    def cleanup(self):
        try:
            if self.cuda_context:
                with self._cuda_context():
                    for _, device_mem, _ in self.inputs + self.outputs:
                        try:
                            device_mem.free()
                        except:
                            pass

                    if self.stream:
                        try:
                            del self.stream
                        except:
                            pass
                        self.stream = None

            if self.trt_context:
                try:
                    del self.trt_context
                except:
                    pass
                self.trt_context = None

            if self.trt_engine:
                try:
                    del self.trt_engine
                except:
                    pass
                self.trt_engine = None

            if self.cuda_context:
                try:
                    while True:
                        try:
                            self.cuda_context.pop()
                        except:
                            break
                    self.cuda_context.detach()
                except:
                    pass
                self.cuda_context = None

            self.inputs.clear()
            self.outputs.clear()
            self.bindings.clear()

            self.is_initialized = False
            self.logger.info("Resource cleanup completed")

        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.cleanup()

    def __del__(self):
        """Destructor"""
        try:
            self.cleanup()
        except:
            pass

def astrabot_resnet_unet_rollout_test():
    import time
    import yaml
    obs_dict = {
                'observation_images_head': np.random.randint(0, 255, (2, 480, 640, 3)).ravel(),
                'observation_images_left_wrist': np.random.randint(0, 255, (2, 480, 640, 3)).ravel(),
                'observation_images_right_wrist': np.random.randint(0, 255, (2, 480, 640, 3)).ravel(),
                'observation_images_chest': np.random.randint(0, 255, (2, 480, 640, 3)).ravel(),
                'observation_states_joint_angle_left': np.random.randn(2, 7).ravel(),
                'observation_states_joint_angle_right': np.random.randn(2, 7).ravel(),
                'observation_states_ee_pose_left': np.random.randn(2, 9).ravel(),
                'observation_states_ee_pose_right': np.random.randn(2, 9).ravel(),
                'observation_states_gripper_left': np.random.randn(2, 1).ravel(),
                'observation_states_gripper_right': np.random.randn(2, 1).ravel(),
            }
    sensor_shape_meta = yaml.safe_load(open("../config/policy/features.yaml", "r"))["features"]
    # -------------------------single model--------------------------------
    infer = AstrabotResnetUnetRollout(
        ckpt_path="/home/wyjun/workspace/develop/policy_learning/weights/0501/h100/resnet/epoch=0180-train_loss=0.010.ckpt",
        sensor_shape_meta=sensor_shape_meta
    )
    infer.setup()
    t1 = time.time()
    for i in range(10):
        result = infer.process(obs_dict)
        print("result: ", result.shape)
        t2 = time.time()
        print("time: ", t2 - t1)
        t1 = t2
    

def astrabot_vit_dit_rollout_test():
    ckpt_path = \
    "/home/wyjun/workspace/develop/astrabot_learning/weights/0512/pour_water/pretrained_model_ema/"
    policy_rollout = AstrabotVitDitRollout(ckpt_path, device="cuda")
    policy_rollout.setup()
    for i in range(1000):
        obs_dict = {
            "observation_images_left_wrist": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_right_wrist": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_chest": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_head": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_states_ee_pose_left": np.random.randn(1, 2, 9).ravel(),
            "observation_states_joint_angle_left": np.random.randn(1, 2, 7).ravel(),
            "observation_states_gripper_left": np.random.randn(1, 2, 1).ravel(),
            "observation_states_ee_pose_right": np.random.randn(1, 2, 9).ravel(),
            "observation_states_joint_angle_right": np.random.randn(1, 2, 7).ravel(),
            "observation_states_gripper_right": np.random.randn(1, 2, 1).ravel(),
        }
        action_pred = policy_rollout.process(obs_dict)
        print("result: ", action_pred.shape)


def astrabot_vit_dit_tensort_rollout_test():
    trt_path = "/home/wyjun/workspace/develop/astrabot_deploy/astrabot_dora/model_format_trans/pour.engine"
    normalizer_path = "/home/wyjun/workspace/develop/astrabot_deploy/astrabot_dora/model_format_trans/normalizer.pt"
    sensor_shape_meta = yaml.safe_load(open("../config/policy/features.yaml", "r"))["features"]
    policy_rollout = AstrabotVitDitTensortRollout(trt_path, normalizer_path, sensor_shape_meta, device="0")
    policy_rollout.setup()
    t1 = time.time()
    for i in range(1000):
        obs_dict = {
            "observation_images_left_wrist": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_right_wrist": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_chest": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_head": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_states_ee_pose_left": np.random.randn(1, 2, 9).ravel(),
            "observation_states_joint_angle_left": np.random.randn(1, 2, 7).ravel(),
            "observation_states_gripper_left": np.random.randn(1, 2, 1).ravel(),
            "observation_states_ee_pose_right": np.random.randn(1, 2, 9).ravel(),
            "observation_states_joint_angle_right": np.random.randn(1, 2, 7).ravel(),
            "observation_states_gripper_right": np.random.randn(1, 2, 1).ravel(),
        }
        action_pred = policy_rollout.process(obs_dict)
        print("result: ", action_pred.shape)
        t2 = time.time()
        print("time: ", t2 - t1)
        t1 = t2


def astrabot_vit_dit_onnx_tensort_rollout_test():
    vit_onnx_path = "/home/nvidia/workspace/wyjun/weight/scan_code/pretrained_model_ema/test2/vit.onnx"
    dit_trt_path = "/home/nvidia/workspace/wyjun/weight/scan_code/pretrained_model_ema/test2/dit.engine"
    normalizer_path = "/home/nvidia/workspace/wyjun/weight/scan_code/pretrained_model_ema/normalizer.pt"
    sensor_shape_meta = yaml.safe_load(open("../config/policy/features.yaml", "r"))["features"]
    # 这里顺序不要改变，是写死的，对应onnx输入
    obs_images = ["observation_images_chest", "observation_images_head", "observation_images_left_wrist", "observation_images_right_wrist"]
    policy_rollout = AstrabotVitDitOnnxTensortRollout(onnx_path=vit_onnx_path, 
                                                      trt_path=dit_trt_path,
                                                      normalizer_path=normalizer_path, 
                                                      sensor_shape_meta=sensor_shape_meta, 
                                                      obs_images=obs_images,
                                                      device="0")
    policy_rollout.setup()
    t1 = time.time()
    for i in range(1000):
        obs_dict = {
            "observation_images_left_wrist": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_right_wrist": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_chest": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_images_head": np.random.randint(0, 255, (1, 2, 480, 640, 3)).ravel(),
            "observation_states_ee_pose_left": np.random.randn(1, 2, 9).ravel(),
            "observation_states_joint_angle_left": np.random.randn(1, 2, 7).ravel(),
            "observation_states_gripper_left": np.random.randn(1, 2, 1).ravel(),
            "observation_states_ee_pose_right": np.random.randn(1, 2, 9).ravel(),
            "observation_states_joint_angle_right": np.random.randn(1, 2, 7).ravel(),
            "observation_states_gripper_right": np.random.randn(1, 2, 1).ravel(),
        }
        action_pred = policy_rollout.process(obs_dict)
        print("result: ", action_pred.shape, i)
        t2 = time.time()
        print("time: ", t2 - t1)
        t1 = t2

if __name__ == "__main__":
    # astrabot_resnet_unet_rollout_test()
    # astrabot_vit_dit_rollout_test()
    astrabot_vit_dit_tensort_rollout_test()
    # astrabot_vit_dit_onnx_tensort_rollout_test()
