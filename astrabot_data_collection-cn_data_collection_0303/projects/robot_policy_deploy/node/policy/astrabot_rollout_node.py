
import os
import dora
import pyarrow as pa
import time
import yaml
from astrabot_rollout import AstrabotRollout, AstrabotPolicyManager




class AstrabotRolloutNode:
    def __init__(self):
        self.policy_cfg_path = str(os.getenv("POLICY_CONFIG"))
        self.multi_task = int(os.getenv("MULTI_TASK", 0))
        self.policy = None
        self.node = None
        self.current_priority = 0

    def setup(self):
        try:
            policy_cfg = yaml.safe_load(open(self.policy_cfg_path, "r"))["policy_node"]
            if self.multi_task:
                self.policy = AstrabotPolicyManager(policy_cfg["multi_models"])
                self.policy.setup()
            else:
                self.policy = AstrabotRollout(policy_cfg["single_model"])
                self.policy.setup()
            print(f"[AstrabotRolloutNode] policy model was loaded successfully ...")
            return True
        except Exception as e:
            print(f"[AstrabotRolloutNode] policy model loading error: {e}")
            return False


    def process(self, obs_dict, metadata):
        action_pred = self.policy.process(obs_dict)
        metadata["action_step"] = action_pred.shape[0]

        return action_pred, metadata


    def process_priority(self, obs_dict, metadata):
        action_pred = self.policy.process(obs_dict, priority=metadata["priority"])
        metadata["action_step"] = action_pred.shape[0]

        return action_pred, metadata


    def run(self):
        t1 = time.time()
        self.node = dora.Node() 
        print(f"[AstrabotRolloutNode] node was initialized, start processing events ...")
        for event in self.node:
            if event["type"] == "INPUT":
                dora_id = event["id"]
                if not self.multi_task:
                    if dora_id == "obs_dict":
                        obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                        action_pred, metadata = self.process(obs_dict, event["metadata"])
                        self.node.send_output("action_pred", pa.array(action_pred.ravel()), metadata=metadata)
                        t2 = time.time()
                        print(f"[AstrabotRolloutNode] The {self.current_priority} model is inferring, taking time: {t2 - t1}")
                        t1 = t2
                else:
                    if dora_id == "obs_dict":
                        obs_dict = event["value"].to_numpy(zero_copy_only=False)[0]
                        event["metadata"]["priority"] = self.current_priority
                        action_pred, metadata = self.process_priority(obs_dict, event["metadata"])
                        self.node.send_output("action_pred", pa.array(action_pred.ravel()), metadata=metadata)
                        t2 = time.time()
                        print(f"[AstrabotRolloutNode] The {self.current_priority} model is inferring, taking time: {t2 - t1}")
                        t1 = t2

                    if "priority" in dora_id:
                        self.current_priority = int(dora_id.split("_")[1])
                        print(f"[AstrabotRolloutNode] priority policy rollouting: {self.current_priority}")

                if dora_id == "stop":
                    print(f"[AstrabotRolloutNode] stop signal was received ...")
                    break

        print(f"[AstrabotRolloutNode] node was exited ...")


def main():
    node = AstrabotRolloutNode()
    if not node.setup():
        return
    node.run()


if __name__ == "__main__":
    main()