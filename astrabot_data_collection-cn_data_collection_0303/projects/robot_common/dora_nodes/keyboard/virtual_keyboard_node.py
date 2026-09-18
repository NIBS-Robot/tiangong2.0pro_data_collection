#!/usr/bin/env python3

import os
import json
import threading
import time
import struct
import glob
import subprocess
import pyarrow as pa
import queue
from http.server import HTTPServer, BaseHTTPRequestHandler
from dora import Node

# Linux Input Event Structure and Constants
EV_KEY = 0x01
EV_SYN = 0x00
SYN_REPORT = 0

KEY_CODES = {
    'space': 57, 'enter': 28, 'tab': 15, 'backspace': 14, 'delete': 111,
    'esc': 1, 'up': 103, 'down': 108, 'left': 105, 'right': 106,
    
    'ctrl': 29, 'ctrl_l': 29, 'ctrl_r': 97,
    'shift': 42, 'shift_l': 42, 'shift_r': 54,
    'alt': 56, 'alt_l': 56, 'alt_r': 100,
    
    'a': 30, 'b': 48, 'c': 46, 'd': 32, 'e': 18, 'f': 33,
    'g': 34, 'h': 35, 'i': 23, 'j': 36, 'k': 37, 'l': 38,
    'm': 50, 'n': 49, 'o': 24, 'p': 25, 'q': 16, 'r': 19,
    's': 31, 't': 20, 'u': 22, 'v': 47, 'w': 17, 'x': 45,
    'y': 21, 'z': 44,
    
    '0': 11, '1': 2, '2': 3, '3': 4, '4': 5,
    '5': 6, '6': 7, '7': 8, '8': 9, '9': 10,
    
    'f1': 59, 'f2': 60, 'f3': 61, 'f4': 62, 'f5': 63, 'f6': 64,
    'f7': 65, 'f8': 66, 'f9': 67, 'f10': 68, 'f11': 87, 'f12': 88,
}


class NativeKeyboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith('/key/'):
            key = self.path[5:]
            success = self.server.keyboard_node.send_key(key)

            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({
                'key': key, 
                'success': success,
                'method': self.server.keyboard_node.get_method(),
                'device': self.server.keyboard_node.get_device_info()
            }).encode())

        elif self.path == '/stats':
            stats = self.server.keyboard_node.get_stats()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(stats).encode())

        elif self.path == '/':
            html_content = self._load_html_template()
            if html_content:
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(html_content.encode())
            else:
                simple_html = self._get_simple_html()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(simple_html.encode())
        else:
            self.send_response(404)
            self.end_headers()

    def _load_html_template(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        possible_paths = [
            os.path.join(current_dir, 'keyboard_control.html'),
            os.path.join(current_dir, 'templates', 'keyboard_control.html'),
            os.path.join(current_dir, '..', 'templates', 'keyboard_control.html'),
            os.path.join(current_dir, '..', 'utils', 'keyboard_control.html'),
            os.path.join(current_dir, '../../../', 'config/astrabot', 'keyboard_control.html'),
            os.path.join(current_dir, '..', 'html', 'keyboard_control.html'),
            'templates/keyboard_control.html',
            'keyboard_control.html'
        ]

        for html_path in possible_paths:
            try:
                if os.path.exists(html_path):
                    with open(html_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        print(f"[Keyboard] ✅ HTML loaded from: {html_path}")
                        return content
            except Exception as e:
                continue

        print("[Keyboard] ⚠️ HTML template not found, using simple version")
        return None



    def log_message(self, format, *args): 
        pass


class NativeKeyboardNode:
    def __init__(self):
        try:
            self.node = Node()
            self.null_msg = pa.array([1])
            self.is_dora = True
            print("[Keyboard] ✅ Dora environment is connected")
        except:
            self.node = None
            self.null_msg = None
            self.is_dora = False

        self.pending_keys = []
        self.pending_lock = threading.Lock()
        
        self.stats = {
            'send_count': 0, 
            'success_count': 0, 
            'error_count': 0, 
            'dora_send_count': 0,
            'dora_error_count': 0,
            'start_time': time.time()
        }

        self.input_devices = self.scan_input_devices()
        self.selected_device = self.find_best_device()

    def queue_key_for_dora(self, key_name):
        if self.is_dora:
            with self.pending_lock:
                self.pending_keys.append(key_name)

    def process_pending_keys(self):
        if not self.is_dora or not self.node or not self.null_msg:
            return

        with self.pending_lock:
            if not self.pending_keys:
                return
            
            key_name = self.pending_keys.pop(0)
        
        try:
            self.node.send_output(key_name, self.null_msg)
            self.stats['dora_send_count'] += 1
            print(f"[Keyboard] 📤 Dora: {key_name}")
        except Exception as e:
            self.stats['dora_error_count'] += 1
            print(f"[Keyboard] ❌ Dora send error: {e}")

    def scan_input_devices(self):
        devices = []
        try:
            for event_file in glob.glob('/dev/input/event*'):
                try:
                    result = subprocess.run([
                        'cat', f'/sys/class/input/{os.path.basename(event_file)}/device/name'
                    ], capture_output=True, text=True, timeout=1)

                    if result.returncode == 0:
                        name = result.stdout.strip()
                        device_type = 'keyboard' if any(keyword in name.lower() for keyword in ['keyboard', 'key', 'input']) else 'unknown'
                        devices.append({
                            'path': event_file,
                            'name': name,
                            'type': device_type,
                            'writable': os.access(event_file, os.W_OK)
                        })
                except:
                    pass
        except Exception as e:
            pass
        return devices

    def find_best_device(self):
        if not self.input_devices:
            return None
        for device in self.input_devices:
            if device['type'] == 'keyboard' and device['writable']:
                return device
        for device in self.input_devices:
            if device['writable']:
                return device
        return self.input_devices[0] if self.input_devices else None

    def get_method(self):
        return 'native_evdev' if (self.selected_device and self.selected_device['writable']) else 'simulation'

    def get_device_info(self):
        return f"{self.selected_device['name']} ({self.selected_device['path']})" if self.selected_device else "no device"

    def get_stats(self):
        uptime = time.time() - self.stats['start_time']
        success_rate = (self.stats['success_count'] / self.stats['send_count'] * 100) if self.stats['send_count'] > 0 else 0
        
        with self.pending_lock:
            pending_count = len(self.pending_keys)
        
        return {
            'send_count': self.stats['send_count'],
            'success_count': self.stats['success_count'],
            'error_count': self.stats['error_count'],
            'dora_send_count': self.stats['dora_send_count'],
            'dora_error_count': self.stats['dora_error_count'],
            'success_rate': round(success_rate, 2),
            'uptime_seconds': round(uptime, 2),
            'device_count': len(self.input_devices),
            'current_device': self.get_device_info(),
            'method': self.get_method(),
            'is_dora_connected': self.is_dora,
            'pending_count': pending_count
        }


    def create_input_event(self, key_code, value):
        sec = int(time.time())
        usec = int((time.time() - sec) * 1000000)
        return struct.pack('LLHHi', sec, usec, EV_KEY, key_code, value)


    def create_sync_event(self):
        sec = int(time.time())
        usec = int((time.time() - sec) * 1000000)
        return struct.pack('LLHHi', sec, usec, EV_SYN, SYN_REPORT, 0)


    def send_key_via_evdev(self, key_name):
        if not self.selected_device or not self.selected_device['writable'] or key_name not in KEY_CODES:
            return False

        try:
            key_code = KEY_CODES[key_name]
            with open(self.selected_device['path'], 'wb') as f:
                f.write(self.create_input_event(key_code, 1))
                f.write(self.create_sync_event())
                f.flush()
                time.sleep(0.01)
                f.write(self.create_input_event(key_code, 0))
                f.write(self.create_sync_event())
                f.flush()
            return True
        except Exception as e:
            return False

    def send_key_simulation(self, key_name):
        return True

    def send_key(self, key_name):
        self.stats['send_count'] += 1
        success = False
        method_used = self.get_method()

        if method_used == 'native_evdev':
            success = self.send_key_via_evdev(key_name)
        else:
            success = self.send_key_simulation(key_name)

        if success:
            self.stats['success_count'] += 1
            print(f"[Keyboard] ✅ {key_name}")
            self.queue_key_for_dora(key_name)
        else:
            self.stats['error_count'] += 1
            print(f"[Keyboard] ❌ {key_name}")

        return success

    def run(self):
        port = int(os.getenv('KEYBOARD_PORT', '8052'))
        print("=" * 60)
        print("🤖 NVIDIA Jetson Keyboard Control System")
        print("=" * 60)
        print(f"🌐 Control Panel: ip:{port}")
        print(f"🔧 Current Method: {self.get_method()}")
        print(f"📱 Using Device: {self.get_device_info()}")
        if self.is_dora:
            print("✅ Dora Connected - Single-thread architecture")
        else:
            print("⚠️ Dora Disconnected - Local mode only")
        print("🧵 All Dora operations in main thread")
        print("=" * 60)

        server = HTTPServer(('192.168.123.102', port), NativeKeyboardHandler)
        server.keyboard_node = self
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        print("[Keyboard] ✅ Service started successfully")

        try:
            if self.is_dora:
                while True:
                    self.process_pending_keys()
                    event = self.node.next(0.01)
                    if event is None:
                        continue
            else:
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            print("[Keyboard] 🛑 User interrupts")
        finally:
            server.shutdown()


if __name__ == "__main__":
    NativeKeyboardNode().run()