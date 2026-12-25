# This applies to both the simulator and the visual worker.
import socket
import sys
def offline(event, args):
    if event in {"socket.connect", "socket.sendto"} and args[0].family in (socket.AF_INET, socket.AF_INET6):
        raise PermissionError("offline CPU trial")
sys.addaudithook(offline)
