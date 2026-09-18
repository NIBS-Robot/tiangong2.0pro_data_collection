import multiprocessing
import subprocess
import sys
import signal
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import timedelta
from livekit import api


class LiveKitServices:
    def __init__(self):
        self.processes = []
        self.app = Flask(__name__)
        CORS(self.app, origins="*")
        self.setup_flask_routes()
        self.setup_signal_handlers()

    def setup_flask_routes(self):
        @self.app.route("/token", methods=["POST"])
        def get_token():
            try:
                data = request.get_json()
                identity = data.get("identity", "xarm_dual_bot")
                display_name = data.get("name", "XArm Dual Bot")
                ttl_hours = data.get("ttl", 24)
                room_name = data.get("room", "my-room")

                token = self.generate_token(
                    identity, display_name, ttl_hours, room_name
                )

                return jsonify(
                    {"token": token, "ttl_hours": ttl_hours, "status": "success"}
                )
            except Exception as e:
                return jsonify({"error": str(e), "status": "error"}), 400

    def generate_token(self, identity, display_name, ttl_hours, room_name):
        token = (
            api.AccessToken()
            .with_identity(identity)
            .with_name(display_name)
            .with_ttl(timedelta(hours=ttl_hours))
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_update_own_metadata=True,
                )
            )
            .to_jwt()
        )
        return token

    def run_token_server(self):
        print("[Token Server] Starting token dispatch server...")
        self.app.run(host="0.0.0.0", port=5000)

    def run_livekit_server(self):
        try:
            print("[LiveKit Server] Starting LiveKit server...")
            process = subprocess.Popen(
                ["livekit-server", "--dev", "--bind", "0.0.0.0"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                bufsize=1,
            )

            while True:
                output = process.stdout.readline()
                if output:
                    print(f"[LiveKit Server] {output.strip()}")
                error = process.stderr.readline()
                if error:
                    print(f"[LiveKit Server] Error: {error.strip()}", file=sys.stderr)

                if process.poll() is not None:
                    break

        except FileNotFoundError:
            print(
                "[LiveKit Server] Error: livekit-server command not found. Please make sure LiveKit is installed."
            )
            sys.exit(1)
        except Exception as e:
            print(f"[LiveKit Server] Error running LiveKit server: {str(e)}")
            sys.exit(1)

    def signal_handler(self, sig, frame):
        print("\nShutting down all services...")
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        print("All services stopped.")
        sys.exit(0)

    def setup_signal_handlers(self):
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)

    def start_services(self):
        # Start token server
        # token_process = multiprocessing.Process(target=self.run_token_server)
        # self.processes.append(token_process)
        # token_process.start()

        # Start LiveKit server
        livekit_process = multiprocessing.Process(target=self.run_livekit_server)
        self.processes.append(livekit_process)
        livekit_process.start()

        print("\nServices started:")
        print("- LiveKit server running on 0.0.0.0 (default port)")
        print("- Token dispatch server running on http://0.0.0.0:5000/token")
        print("\nPress Ctrl+C to stop all services")

        # Keep the main process running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            self.signal_handler(signal.SIGINT, None)


def main():
    services = LiveKitServices()
    # services.start_services()
    services.run_token_server()
    # services.run_livekit_server()


if __name__ == "__main__":
    main()

    # Example curl command to get token:
    # curl -X POST http://192.168.10.13:5000/token \
    #  -H "Content-Type: application/json" \
    #  -d '{"identity": "Quest", "name": "Quest", "ttl": 12, "room": "my-room"}'
