#!/usr/bin/env bash
# Let users in the group plugdev open FLIR USB cameras, and raise the kernel's
# USB buffer limit, which is too small for 5 MP images (16 MB by default).
#
#   sudo scripts/jetson/setup-flir-usb.sh
#
# Safe to run again; no reboot needed. To undo it, delete the two files below and reboot.
set -euo pipefail
if [[ $EUID -ne 0 ]]; then
  echo "run with sudo" >&2
  exit 1
fi
limit=/sys/module/usbcore/parameters/usbfs_memory_mb
echo 'SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{idVendor}=="1e10", MODE="0664", GROUP="plugdev"' \
  > /etc/udev/rules.d/40-kinlab-flir.rules
echo "w $limit - - - - 1000" > /etc/tmpfiles.d/kinlab-usbfs.conf
udevadm control --reload-rules
udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=1e10
udevadm settle
systemd-tmpfiles --create /etc/tmpfiles.d/kinlab-usbfs.conf
echo "USB buffer limit: $(cat "$limit") MB"
