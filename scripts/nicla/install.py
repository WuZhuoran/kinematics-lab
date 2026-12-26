"""Install the stream script on a Nicla Vision connected by USB.

    python3 scripts/nicla/install.py             # update the script, keep the Wi-Fi settings
    python3 scripts/nicla/install.py --wifi      # also ask for a Wi-Fi network and password
    python3 scripts/nicla/install.py --no-wifi   # also remove the Wi-Fi settings

Needs only Python and access to the serial port, not the board's USB drive. It
uses the debug protocol that OpenMV firmware speaks at 921600 baud, the same way
as OpenMV IDE, to write the files on the board, compare their checksums and
restart it.

The password is stored only on the board, in wifi.json, as plain text. Anyone who
plugs in the board can read it.
"""

import argparse
import getpass
import hashlib
import json
import os
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

DEBUG_BAUD = "B921600"
COMMAND = 0x30
SCRIPT_EXEC, SCRIPT_STOP, SYS_RESET, TX_BUF_LEN, TX_BUF = 0x05, 0x06, 0x0C, 0x8E, 0x8F
RESTART_S = 10

# Runs on the board. FILES maps names to contents, or to None to delete the file.
WRITE_FILES = """
import binascii, hashlib, os
for name, content in FILES.items():
    if content is None:
        try:
            os.remove(name)
        except OSError:
            pass
        print("KLDONE", name, "removed")
        continue
    with open(name, "wb") as file:
        file.write(content)
    with open(name, "rb") as file:
        digest = binascii.hexlify(hashlib.sha256(file.read()).digest()).decode()
    print("KLDONE", name, digest)
os.sync()
print("KLEND")
"""


class InstallError(Exception):
    """The board can't be reached or didn't store the files."""


class DebugPort:
    """OpenMV's debug protocol on a USB serial port."""

    def __init__(self, path: Path) -> None:
        import termios
        import tty

        try:
            self._fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
        except OSError as error:
            raise InstallError(f"cannot open {path}: {error.strerror}") from error
        attributes = termios.tcgetattr(self._fd)
        tty.cfmakeraw(attributes)
        attributes[4] = attributes[5] = getattr(termios, DEBUG_BAUD)
        termios.tcsetattr(self._fd, termios.TCSANOW, attributes)
        time.sleep(0.3)  # the firmware switches protocols when the rate changes

    def close(self) -> None:
        os.close(self._fd)

    def command(self, code: int, data: bytes = b"") -> None:
        os.write(self._fd, struct.pack("<BBI", COMMAND, code, len(data)))
        view = memoryview(data)
        while view:
            view = view[os.write(self._fd, view) :]

    def query(self, code: int, size: int) -> bytes:
        os.write(self._fd, struct.pack("<BBI", COMMAND, code, size))
        data = b""
        while len(data) < size:
            if not select.select([self._fd], [], [], 2.0)[0]:
                raise InstallError("the board does not answer; is another program using it?")
            data += os.read(self._fd, size - len(data))
        return data

    def run_script(self, source: str, end: str, timeout_s: float) -> str:
        """Run MicroPython on the board and return what it prints, up to `end`."""
        self.command(SCRIPT_STOP)
        time.sleep(0.5)
        self.command(SCRIPT_EXEC, source.encode())
        output = ""
        deadline = time.monotonic() + timeout_s
        while end not in output:
            if time.monotonic() > deadline:
                raise InstallError(f"the board did not finish writing; it printed {output!r}")
            time.sleep(0.05)
            (waiting,) = struct.unpack("<I", self.query(TX_BUF_LEN, 4))
            if waiting:
                output += self.query(TX_BUF, waiting).decode(errors="replace")
        return output


def find_port() -> Path:
    """Serial port of the only connected Nicla Vision."""
    ports = sorted(Path("/dev/serial/by-id").glob("usb-Arduino_Nicla_Vision*"))
    if len(ports) != 1:
        raise InstallError(f"expected one Nicla Vision on USB, found {len(ports)}")
    return ports[0]


def ask_for_wifi() -> bytes:
    """Ask for the network and password and return the contents of wifi.json."""
    listed = subprocess.run(
        ["nmcli", "-t", "-f", "ACTIVE,SSID", "device", "wifi"], capture_output=True, text=True
    )
    current = next((line[4:] for line in listed.stdout.splitlines() if line.startswith("yes:")), "")
    print("The Nicla only supports 2.4 GHz networks.")
    ssid = input(f"Wi-Fi network{f' [{current}]' if current else ''}: ") or current
    if not ssid:
        raise InstallError("no network given")
    password = getpass.getpass(f"Password for {ssid}: ")
    return json.dumps({"ssid": ssid, "password": password}).encode()


def install(port: DebugPort, files: dict[str, bytes | None]) -> None:
    """Write `files` to the board and check that they were stored correctly."""
    output = port.run_script(f"FILES = {files!r}\n{WRITE_FILES}", "KLEND", timeout_s=30.0)
    for name, content in files.items():
        expected = "removed" if content is None else hashlib.sha256(content).hexdigest()
        if f"KLDONE {name} {expected}" not in output:
            raise InstallError(f"{name} was not stored correctly on the board")


def main() -> int:
    """Install the script and restart the board."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    wifi = parser.add_mutually_exclusive_group()
    wifi.add_argument("--wifi", action="store_true", help="ask for a Wi-Fi network and password")
    wifi.add_argument("--no-wifi", action="store_true", help="remove the Wi-Fi settings")
    args = parser.parse_args()
    files: dict[str, bytes | None] = {"main.py": Path(__file__).with_name("main.py").read_bytes()}
    try:
        path = find_port()
        if args.wifi:
            files["wifi.json"] = ask_for_wifi()
        elif args.no_wifi:
            files["wifi.json"] = None
        port = DebugPort(path)
        try:
            install(port, files)
            port.command(SYS_RESET)
            time.sleep(0.3)
        finally:
            port.close()
    except InstallError as error:
        print(f"not installed: {error}", file=sys.stderr)
        return 1
    print(f"Installed {', '.join(files)}. The board restarts; waiting {RESTART_S} s.")
    time.sleep(RESTART_S)
    print("Ready when its LED blinks blue.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
