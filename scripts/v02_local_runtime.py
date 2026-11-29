# SPDX-License-Identifier: MIT
# Copyright (c) 2026 unixyo
"""Restrict benchmark HTTP clients to a listener owned by their own process."""
from pathlib import Path
import os
import socket

def assert_port_available(port):
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        try:
            probe.bind(("127.0.0.1",port))
        except OSError as exc:
            raise RuntimeError(f"Refusing to start: localhost port {port} is already occupied") from exc

def owns_listening_port(port):
    sockets=set()
    for fd in Path("/proc/self/fd").iterdir():
        try:
            value=os.readlink(fd)
        except OSError:
            continue
        if value.startswith("socket:["):
            sockets.add(value[8:-1])
    for path in ("/proc/net/tcp","/proc/net/tcp6"):
        try:
            lines=Path(path).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields=line.split()
            if len(fields)>9 and fields[3]=="0A" and int(fields[1].split(":")[1],16)==port and fields[9] in sockets:
                return True
    return False

def require_owned_listener(port):
    if not owns_listening_port(port):
        raise ConnectionError(f"No listener on port {port} owned by this benchmark process")
