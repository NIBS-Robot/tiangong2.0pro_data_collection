"""
Fake teleop source — a drop-in replacement for teleop_livekit_node.py that needs
no headset, no LiveKit server and no robot_daemon.

It emits the same outputs the real teleop node emits (Action_L / Action_R with
`is_valid` metadata, plus button edges) on a scripted timeline, so the whole
collection pipeline — control node, data buffer, recorder — can be exercised
end to end:

    START_DELAY   seconds of idle
    episode 1:    Button_A (start) -> EPISODE_SECONDS of motion -> Button_A (stop)
                  -> LABEL_DELAY -> LABEL button (save the episode)
                  -> Button_B pulse (re-arm the skill for the next episode)
    episode 2..N: same
    then:         Fun_Button_Y (terminate the graph) and exit

Every button is emitted as a click (down for one tick, up on the next), never
as a level — the recorder only reacts to the rising edge of Button_A.

The Button_B pulse between episodes matters: the recorder drops the skill
sequence when an episode is saved and only re-arms on the next `update_skill`
event, which the planning node emits when it is reset.

Env knobs:
    NUM_EPISODES      number of episodes to record            (default 2)
    EPISODE_SECONDS   length of one episode                    (default 8)
    START_DELAY       idle time before the first episode       (default 3)
    LABEL_DELAY       pause between stopping and labelling     (default 2)
    STATUS_LABEL      saving label, one of DatasetEpisodeQuality
                      'smooth' | 'corrected' | 'fail' | 'abort' (default smooth)
    MOTION_GAIN       scale of the relative arm motion         (default 1.0)
    ANCHOR_ORIGIN     seconds of 'tracking lost' actions sent at startup, so
                      the control node anchors its origin to the robot's real
                      EE pose (default 1.5; 0 disables)
    TERMINATE         send Fun_Button_Y at the end (1/0)       (default 1)

Use it by pointing the dataflow's `teleop` node at this file and dropping the
`robot_daemon` node (see tiangong2pro_data_collection_fake.yaml).
"""

import os
import time
import math
import dora
import pyarrow as pa
import numpy as np


# One rotation about z, written out so the node needs no scipy.
def _quat_z(angle: float):
    half = angle / 2.0
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def _env(name: str, default):
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return bool(int(raw))
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


class FakeTeleopNode:
    def __init__(self):
        self.node = dora.Node()

        self.num_episodes = _env("NUM_EPISODES", 2)
        self.episode_seconds = _env("EPISODE_SECONDS", 8.0)
        self.start_delay = _env("START_DELAY", 3.0)
        self.label_delay = _env("LABEL_DELAY", 2.0)
        self.motion_gain = _env("MOTION_GAIN", 1.0)
        # The controller composes its published target as `origin * delta`, and
        # `origin` only snaps to the robot's real EE pose when an action arrives
        # marked invalid (that is what happens on the headset when tracking is
        # lost). Without this startup window the origin stays at identity and
        # the commanded targets sit at the robot's base, so the arms barely
        # move. The window is placed after the control node has connected TF.
        self.anchor_seconds = _env("ANCHOR_ORIGIN", 1.5)
        self.anchor_until = 1.0 + self.anchor_seconds if self.anchor_seconds > 0 else 0.0
        self.terminate = bool(_env("TERMINATE", 1))
        self.status_label = str(_env("STATUS_LABEL", "smooth"))

        self.tick_interval = 0.066  # 15 Hz, matching the recorder FPS.
        self.start_time = None
        # Offset anchors so the two arms do not trace the same path.
        self.anchor = {"left": 1.0, "right": -1.0}
        self.prev_button = {}
        # Every button is a click (one tick down, the next tick up) rather than
        # a level: the recorder only acts on the *rising* edge of Button_A, so a
        # level signal would be read as "start" once and then "stop" at the
        # start of the following episode.
        self.pulse_width = 0.05
        self.release_at = {}
        self.schedule = self._build_schedule()

        print(
            f"[fake_teleop] {self.num_episodes} episode(s) of {self.episode_seconds}s, "
            f"start delay {self.start_delay}s, label '{self.status_label}'."
        )

    def _action(self, side, t_episode, episode_index):
        """Relative EE action [x, y, z, qx, qy, qz, qw, gripper] for one arm."""
        sign = self.anchor[side]
        # Phase offset per episode keeps the motion from repeating exactly.
        phase = 0.7 * episode_index
        w = 2.0 * math.pi / 4.0  # one cycle every 4 s

        x = 0.04 * math.sin(w * t_episode + phase)
        y = sign * (0.03 + 0.04 * math.cos(w * t_episode + phase))
        z = 0.03 * math.sin(0.5 * w * t_episode)
        quat = _quat_z(sign * 0.2 * math.sin(w * t_episode + phase))
        # Gripper: closed on the second half of each cycle.
        gripper = 0.0 if (t_episode % 4.0) < 2.0 else 1.0

        return np.array(
            [x, y, z, quat[0], quat[1], quat[2], quat[3], gripper],
            dtype=np.float32,
        ) * np.array([self.motion_gain] * 7 + [1.0], dtype=np.float32)

    def _send_action(self, side, action, valid=True):
        self.node.send_output(
            f"Action_{side[0].upper()}",
            pa.array(action),
            metadata={
                "is_valid": valid,
                "is_relative": True,
                "is_valid_action": valid,
            },
        )

    def _send_button(self, name, pressed):
        """Buttons are edge-triggered, exactly like the real teleop node."""
        if self.prev_button.get(name) == pressed:
            return
        self.prev_button[name] = pressed
        self.node.send_output(name, pa.array([pressed]))
        print(f"[fake_teleop] {name} -> {pressed}")

    def _build_schedule(self):
        """Absolute-time (seconds since start) list of button clicks.

        Per episode: click Button_A to start, click it again to stop, then click
        the status button that saves the episode with its label, then a short
        Button_B click so the planning node re-emits the skill sequence.
        """
        cycle = self.episode_seconds + self.label_delay
        events = []
        for i in range(self.num_episodes):
            t_start = self.start_delay + i * cycle
            t_stop = t_start + self.episode_seconds
            events.append((t_start, "Button_A"))
            events.append((t_stop, "Button_A"))
            events.append((t_stop + 0.6 * self.label_delay, self._label_button()))
            events.append((t_stop + 0.85 * self.label_delay, "Button_B"))
        return sorted(events)

    def _label_button(self):
        """The status_* input the recorder maps to self.status_label."""
        return {
            "smooth": "Fun_JS_right_push_up",
            "corrected": "Fun_JS_right_push_left",
            "fail": "Fun_JS_right_push_down",
            "abort": "Fun_JS_right_push_right",
        }[self.status_label]

    def _tick(self):
        now = time.time()
        if self.start_time is None:
            self.start_time = now

        elapsed = now - self.start_time
        total_seconds = (
            self.start_delay
            + self.num_episodes * (self.episode_seconds + self.label_delay)
        )

        if elapsed >= total_seconds:
            if self.terminate:
                self._send_button("Fun_Button_Y", True)
            return False

        # Release buttons whose click has been held long enough. A click only
        # needs to outlive one tick; the next tick releases it.
        for name in [n for n, t in self.release_at.items() if elapsed >= t]:
            self._send_button(name, False)
            del self.release_at[name]

        # Fire every click that has come due.
        while self.schedule and elapsed >= self.schedule[0][0]:
            _, name = self.schedule.pop(0)
            self._send_button(name, True)
            self.release_at[name] = elapsed + self.pulse_width

        # Which episode cycle we are in, and how far into it. The arms hold
        # still at the end pose outside the recording window.
        if elapsed < self.start_delay:
            episode_index, t_episode = 0, 0.0
        else:
            cycle = self.episode_seconds + self.label_delay
            t_since = elapsed - self.start_delay
            episode_index = min(int(t_since // cycle), self.num_episodes - 1)
            t_in_cycle = t_since - episode_index * cycle
            t_episode = min(t_in_cycle, self.episode_seconds)

        # Arms always stream — the control node only follows while flags are set.
        # During the startup window the actions are marked invalid so the
        # control node re-anchors its origin to the robot's current EE pose.
        valid = elapsed >= self.anchor_until
        for side in ("left", "right"):
            self._send_action(side, self._action(side, t_episode, episode_index), valid)

        return True

    def run(self):
        print("[fake_teleop] spinning ...")
        try:
            for event in self.node:
                if event["type"] != "INPUT":
                    continue
                if event["id"] == "tick":
                    if not self._tick():
                        print("[fake_teleop] script finished.")
                        break
                elif event["id"] == "stop":
                    break
        except KeyboardInterrupt:
            pass
        finally:
            # Give the recorder a moment to flush before the graph tears down.
            time.sleep(2.0)
            print("[fake_teleop] stopped.")


def main():
    FakeTeleopNode().run()


if __name__ == "__main__":
    main()
