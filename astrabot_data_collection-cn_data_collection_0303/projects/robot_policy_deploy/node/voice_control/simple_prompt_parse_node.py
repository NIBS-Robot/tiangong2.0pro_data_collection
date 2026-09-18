import dora
import pyarrow as pa


def parse_simple_prompt(transcript_text: str):
    """
    Parse the simple prompt from the transcript text.
    """
    transcript_text = transcript_text.lower()
    if (
        "stop" in transcript_text
        or "wait" in transcript_text
        or "暂停" in transcript_text
        or "等" in transcript_text
        or "停止" in transcript_text
    ):
        return "stop_rollout", True
    elif (
        "start" in transcript_text
        or "continue" in transcript_text
        or "开始" in transcript_text
    ):
        return "start_rollout", True
    elif (
        "reset" in transcript_text
        or "home" in transcript_text
        or "重置" in transcript_text
    ):
        return "reset", True
    elif "pick" in transcript_text or "拿" in transcript_text:
        return "pick", True
    elif "place" in transcript_text or "放" in transcript_text:
        return "place", True
    else:
        return "prompt", transcript_text


def main():
    node = dora.Node()
    # print("[Policy Node] Spinning.")
    for event in node:
        if event["type"] == "INPUT":
            # event: Getting event from teleop node.
            dora_id = event["id"]
            match dora_id:
                case "transcript_text":
                    transcript_text = event["value"].to_numpy(zero_copy_only=False)[0]
                    print(f"[VoiceControlNode] Transcript text: {transcript_text}")
                    topic, content = parse_simple_prompt(transcript_text)
                    print(f"[VoiceControlNode] {topic} updated to: {content}")
                    node.send_output(topic, pa.array([content]))
                case "stop":
                    break
    print("[Policy Node] Exiting.")
    return


if __name__ == "__main__":
    main()
