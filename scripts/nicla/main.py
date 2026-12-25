# Kinematics Lab stream script for the Arduino Nicla Vision (OpenMV firmware).
#
# Copy this file to the Nicla's USB drive as `main.py` and reset the board; see
# docs/development/nicla-vision.md. It sends JPEG frames over USB serial to
# `kinematics_lab.capture.nicla_source`, one frame per request, using the
# protocol described in that module. This is MicroPython: it runs on the
# Nicla, not on the Jetson. Tested with OpenMV firmware 4.3.3.
#
# LEDs: blue blinks while no host has the port open; green is on while a host
# is connected.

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

usb = pyb.USB_VCP()
# Frame bytes can contain 0x03, which would otherwise raise KeyboardInterrupt.
usb.setinterrupt(-1)
green = pyb.LED(2)
blue = pyb.LED(3)


def recv_exact(size):
    data = b""
    while len(data) < size:
        chunk = usb.recv(size - len(data), timeout=1000)
        if not chunk:
            return None
        data += chunk
    return data


def reply(magic, payload):
    send_all(magic + struct.pack("<I", len(payload)) + payload)


def send_all(data):
    # usb.send() gives up after its timeout and returns the bytes it sent. Keep
    # going while the host is connected, so a host that pauses reading gets the
    # rest of the frame instead of half of it.
    data = memoryview(data)
    sent = 0
    while sent < len(data):
        if not usb.isconnected():
            return
        sent += usb.send(data[sent:], timeout=SEND_TIMEOUT_MS)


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


def send_frame(counter, quality):
    image = sensor.snapshot()
    ticks = time.ticks_ms()
    image.compress(quality=quality)
    send_all(struct.pack("<4sIII", b"KLFR", counter, ticks, image.size()))
    send_all(image)


def main():
    window = b""
    quality = None
    counter = 0
    while True:
        if not usb.isconnected():
            quality = None
            green.off()
            blue.toggle()
            time.sleep_ms(250)
            continue
        blue.off()
        green.on()
        byte = usb.recv(1, timeout=100)
        if not byte:
            continue
        window = (window + byte)[-4:]
        try:
            if window == b"KLHI":
                window = b""
                arguments = recv_exact(5)
                if arguments is None:
                    continue
                width, height, requested_quality = struct.unpack("<HHB", arguments)
                info = configure(width, height, requested_quality)
                quality = requested_quality
                counter = 0
                reply(b"KLOK", json.dumps(info).encode())
            elif window == b"KLFR" and quality is not None:
                window = b""
                send_frame(counter, quality)
                counter += 1
        except (OSError, RuntimeError, ValueError, MemoryError) as error:
            # Report to the host, which reconnects. OpenMV IDE stops scripts with a
            # plain Exception, so that one must not be caught here.
            quality = None
            reply(b"KLER", (type(error).__name__ + ": " + str(error)).encode())


main()
