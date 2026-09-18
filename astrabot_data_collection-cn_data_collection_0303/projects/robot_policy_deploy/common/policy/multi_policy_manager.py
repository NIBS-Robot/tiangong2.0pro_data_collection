import torch
import threading
from typing import Dict
from policy_learning.policy.factory import make_policy
from policy_learning.policy.common.policy_configs import PreTrainedConfig
from policy_learning.policy.common.pretrained_policy import PreTrainedPolicy
import time


class BasePolicyCoordinator:
    """
    Provides base policy lifecycle management functionalities.
    """
    def __init__(self, model_config_mapping: Dict[str, PreTrainedConfig]):

        self.model_config_mapping = model_config_mapping  # {model_id: PreTrainedConfig}
        self.model_dict: Dict[str, PreTrainedPolicy] = {}  # {model_id: PreTrainedPolicy}
        self.model_dict_lock = threading.Lock()  # Lock for model_dict.
        self.current_model_id: str | None = None  # Current live model id.
        self.policy_loaded_event = threading.Event()  # Event to inform that the policy is loaded.
        self.policy_loaded_event.set()

    @property
    def policy(self) -> PreTrainedPolicy | None:
        """
        Returns the current live policy.
        """
        return (
            self.model_dict[self.current_model_id]
            if self.current_model_id
            else None
        )

    def _promote_policy_to_gpu(self, model_id: str, device):
        """
        Promote the policy from CPU to GPU, Blocking.
        """
        start_time = time.time()
        self.model_dict[model_id].to(device)
        print(f"[TIMING] Promoted policy to GPU: {model_id} in {time.time() - start_time:.2f}s")

    def _release_policy(self, model_id: str, kill_policy: bool = False):
        """
        Release the policy either by deleting it or by moving it to CPU.
        """
        start_time = time.time()
        if kill_policy:
            with self.model_dict_lock:
                del self.model_dict[model_id]
        else:
            self.model_dict[model_id].to("cpu", non_blocking=True)
        torch.cuda.empty_cache()
        print(f"[TIMING] Released policy: {model_id} in {time.time() - start_time:.2f}s")

    def load_policy(self, model_id: str, device: str = "cpu"):
        """
        Load policy, defaults to CPU.
        """
        policy = make_policy(
            self.model_config_mapping[model_id],
            device=device,
            ds_meta=None,
            task_cfg=None,
            use_compile=False
        )
        with self.model_dict_lock:
            self.model_dict[model_id] = policy

    def async_load_policy(self, model_id: str):
        """
        Load the policy in the background.
        """
        load_thread = threading.Thread(
            target=self._load_policy_fn,
            args=(model_id,),
            daemon=True,
        )
        load_thread.start()

    def _load_policy_fn(self, model_id: str):
        """
        Load the policy, get loaded_policy_event informed when done.
        """
        try:
            self.policy_loaded_event.clear()
            print(f"[Thread] Start loading policy: {model_id}")
            start_time = time.time()
            self.load_policy(model_id)
            print(f"[Thread] Async loaded policy: {model_id} in {time.time() - start_time:.2f}s")
            self.policy_loaded_event.set()
        except Exception as _:
            print(f"[Thread] Failed to load policy: {model_id}")
        finally:
            self.policy_loaded_event.set()


class SequentialSkillPolicyManager(BasePolicyCoordinator):
    """
    Wrapper class for a policy to be used in deployment.
    Should include sensor preprocessor and dataset postprocessor.

    Currently we assume a sequential skill execution.
    """
    def __init__(
        self,
        skill_policy_config_mapping: Dict[str, PreTrainedConfig],
        max_model_parallel_size: int | None = 2,  # Current logic only supports 2.
        gpu_device: str = "cuda",
    ):
        super().__init__(skill_policy_config_mapping)
        self.gpu_device = gpu_device
        self.skill_sequence = list(self.model_config_mapping.keys())

        self.max_model_parallel_size = (
            max_model_parallel_size
            if max_model_parallel_size is not None
            else len(self.skill_sequence)
        )

        # # initialize the policies.
        # for i in range(self.max_model_parallel_size):
        #     skill_id = self.skill_sequence[i]
        #     self.model_dict[skill_id] = self.load_policy(skill_id)

        # initialize the first policy.
        self.current_model_id = None
        self.current_model_index = None

        self.next_skill()  # proceed to the first skill.
        # breakpoint()

    def next_skill(self):
        if self.current_model_index == len(self.skill_sequence) - 1:
            print(f"[Wrapper] Reached the end of the skill sequence.")
            return
        if self.current_model_id is not None:
            self._release_policy(self.current_model_id, kill_policy=True)

            # Wait till next policy is loaded.
            self.current_model_index += 1
            self.current_model_id = self.skill_sequence[self.current_model_index]
        else:
            self.current_model_index = 0
            self.current_model_id = self.skill_sequence[0]

        while True:
            # If next skill is yet to be loaded, wait for it to be loaded.
            self.policy_loaded_event.wait(timeout=10)
            if self.current_model_id in self.model_dict:
                # If the policy is loaded, break.
                break
            else:
                # If the policy is not loaded, load it, and wait for it to be loaded.
                print(f"[Wrapper] Loading policy {self.current_model_id}...")
                self.async_load_policy(self.current_model_id)
                self.policy_loaded_event.clear()  # Block this loop immediately.

        self._promote_policy_to_gpu(self.current_model_id, self.gpu_device)
        print(f"Curent live policy: {self.current_model_id}")
        if self.current_model_index < len(self.skill_sequence) - 1:
            # If not the last skill, load the next policy.
            self.async_load_policy(self.skill_sequence[self.current_model_index + 1])
            print(f"[Wrapper] Started caching next policy: {self.skill_sequence[self.current_model_index + 1]}")
