# Kinematics Lab stream script for the Arduino Nicla Vision (OpenMV firmware).
#
# Install it with scripts/nicla/install.py; see docs/development/nicla-vision.md.
# It sends JPEG frames to `kinematics_lab.capture.nicla_source`, one frame per
# request, using the protocol described in that module. This is MicroPython: it
# runs on the Nicla, not on the Jetson. Tested with OpenMV firmware 4.3.3.
#
# The host connects over USB serial. If the board's drive holds a wifi.json with
# "ssid" and "password", the board also joins that network and accepts one TCP
# connection at a time on port 5600. USB always has priority.
#
# LEDs: blue blinks while no host is connected; green is on while one is; red is
# on while Wi-Fi is set up but not connected.

import errno
import json
import struct
import time

import omv
import pyb
import sensor

PROTOCOL = 1
FRAMESIZES = {(160, 120): sensor.QQVGA, (320, 240): sensor.QVGA, (640, 480): sensor.VGA}
SETTLE_MS = 1000
WARMUP_FRAMES = 10
SEND_TIMEOUT_MS = 1000
WIFI_CONFIG = "wifi.json"
WIFI_PORT = 5600
WIFI_RETRY_MS = 20000

red = pyb.LED(1)
green = pyb.LED(2)
blue = pyb.LED(3)


class UsbLink:
    def __init__(self):
        self.usb = pyb.USB_VCP()
        # Frame bytes can contain 0x03, which would otherwise raise KeyboardInterrupt.
        self.usb.setinterrupt(-1)

    def connected(self):
        return self.usb.isconnected()

    def recv(self, size, timeout_ms):
        return self.usb.recv(size, timeout=timeout_ms)

    def send(self, data):
        return self.usb.send(data, timeout=SEND_TIMEOUT_MS)


class WifiLink:
    def __init__(self, config, usb):
        import socket

        import network

        self.ssid = config["ssid"]
        self.password = config["password"]
        self.usb = usb
        self.client = None
        self.retry_at = time.ticks_ms()
        self.wlan = network.WLAN(network.STA_IF)
        self.wlan.deinit()
        self.wlan.active(True)
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("", WIFI_PORT))
        self.server.listen(1)
        self.server.setblocking(False)

    def status(self):
        if not self.wlan.isconnected():
            return {"connected": False}
        return {"connected": True, "address": self.wlan.ifconfig()[0], "port": WIFI_PORT}

    def poll(self):
        # Join the network if needed and accept a waiting host. Never waits, so
        # a missing network doesn't hold up USB.
        if not self.wlan.isconnected():
            red.on()
            self.drop()
            if time.ticks_diff(time.ticks_ms(), self.retry_at) >= 0:
                self.retry_at = time.ticks_add(time.ticks_ms(), WIFI_RETRY_MS)
                try:  # noqa: SIM105 - MicroPython has no contextlib
                    self.wlan.connect(self.ssid, self.password)
                except OSError:
                    pass  # try again after WIFI_RETRY_MS
            return
        red.off()
        try:
            client, _ = self.server.accept()
        except OSError:
            return
        # A host that reconnects replaces its lost connection.
        self.drop()
        self.client = client

    def drop(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def connected(self):
        if self.client is not None and self.usb.connected():
            self.drop()
        return self.client is not None

    def recv(self, size, timeout_ms):
        try:
            self.client.settimeout(timeout_ms / 1000)
            data = self.client.recv(size)
        except OSError as error:
            if error.errno in (errno.EAGAIN, errno.ETIMEDOUT):
                self.poll()
            else:
                self.drop()
            return b""
        if not data:
            self.drop()  # the host closed the connection
        return data

    def send(self, data):
        try:
            self.client.settimeout(SEND_TIMEOUT_MS / 1000)
            return self.client.send(data)
        except OSError as error:
            if error.errno not in (errno.EAGAIN, errno.ETIMEDOUT):
                self.drop()
            return 0


def recv_exact(link, size):
    data = b""
    while len(data) < size:
        chunk = link.recv(size - len(data), 1000)
        if not chunk:
            return None
        data += chunk
    return data


def reply(link, magic, payload):
    send_all(link, magic + struct.pack("<I", len(payload)) + payload)


def send_all(link, data):
    # send() gives up after its timeout and returns the bytes it sent. Keep
    # going while the host is connected, so a host that pauses reading gets the
    # rest of the frame instead of half of it.
    data = memoryview(data)
    sent = 0
    while sent < len(data):
        if not link.connected():
            return
        sent += link.send(data[sent:])


def configure(width, height, quality):
    framesize = FRAMESIZES.get((width, height))
    if framesize is None:
        raise ValueError("unsupported size " + str(width) + "x" + str(height))
    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality " + str(quality) + " is not in 1..100")
    sensor.reset()
    sensor.set_pixformat(sensor.RGB565)
    sensor.set_framesize(framesize)
    sensor.skip_frames(time=SETTLE_MS)
    start = time.ticks_ms()
    for _ in range(WARMUP_FRAMES):
        sensor.snapshot().compress(quality=quality)
    elapsed_ms = max(1, time.ticks_diff(time.ticks_ms(), start))
    return {
        "protocol": PROTOCOL,
        "firmware": omv.version_string(),
        "board": omv.board_type(),
        "board_id": omv.board_id(),
        "sensor_id": sensor.get_id(),
        "width": sensor.width(),
        "height": sensor.height(),
        "jpeg_quality": quality,
        "warmup_fps": WARMUP_FRAMES * 1000 / elapsed_ms,
    }


def send_frame(link, counter, quality):
    image = sensor.snapshot()
    ticks = time.ticks_ms()
    image.compress(quality=quality)
    send_all(link, struct.pack("<4sIII", b"KLFR", counter, ticks, image.size()))
    send_all(link, image)


def serve(link, wifi_status):
    window = b""
    quality = None
    counter = 0
    while link.connected():
        byte = link.recv(1, 100)
        if not byte:
            continue
        window = (window + byte)[-4:]
        try:
            if window == b"KLHI":
                window = b""
                arguments = recv_exact(link, 5)
                if arguments is None:
                    continue
                width, height, requested_quality = struct.unpack("<HHB", arguments)
                info = configure(width, height, requested_quality)
                info["wifi"] = wifi_status()
                quality = requested_quality
                counter = 0
                reply(link, b"KLOK", json.dumps(info).encode())
            elif window == b"KLFR" and quality is not None:
                window = b""
                send_frame(link, counter, quality)
                counter += 1
        except (OSError, RuntimeError, ValueError, MemoryError) as error:
            # Report to the host, which reconnects. OpenMV IDE stops scripts with a
            # plain Exception, so that one must not be caught here.
            quality = None
            reply(link, b"KLER", (type(error).__name__ + ": " + str(error)).encode())


def start_wifi(usb):
    """Return the Wi-Fi link, or None and what to report about it."""
    try:
        with open(WIFI_CONFIG) as file:
            config = json.load(file)
    except OSError:
        return None, None
    except ValueError:
        return None, {"connected": False, "error": WIFI_CONFIG + " is not valid JSON"}
    if not isinstance(config, dict) or "ssid" not in config or "password" not in config:
        return None, {"connected": False, "error": WIFI_CONFIG + " needs ssid and password"}
    try:
        return WifiLink(config, usb), None
    except OSError as error:
        # USB must keep working when Wi-Fi can't start.
        return None, {"connected": False, "error": type(error).__name__ + ": " + str(error)}


def main():
    usb = UsbLink()
    wifi, problem = start_wifi(usb)
    if problem:
        red.on()

    def wifi_status():
        return wifi.status() if wifi else problem

    while True:
        if wifi:
            wifi.poll()
        link = None
        if usb.connected():
            link = usb
        elif wifi and wifi.connected():
            link = wifi
        if link is None:
            blue.toggle()
            time.sleep_ms(250)
            continue
        blue.off()
        green.on()
        serve(link, wifi_status)
        green.off()


main()
