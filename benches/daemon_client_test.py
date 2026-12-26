"""Exercise DKSV framing and export lifetimes without a model or GPU."""

import json
import socket
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from dinkster_runtime import DinksterCancelledError, DinksterDaemonClient, WireTensor


def frame(header, size=0):
    raw = json.dumps(header).encode()
    return struct.pack("<4sIIQ", b"DKSV", 1, len(raw), size) + raw


class DaemonClientTest(unittest.TestCase):
    def exchange(self, reply, progress=None):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            endpoint = f"tcp://127.0.0.1:{listener.getsockname()[1]}"
            with DinksterDaemonClient(endpoint, timeout=2) as client, listener.accept()[0] as peer:
                peer.sendall(reply)
                peer.shutdown(socket.SHUT_WR)
                released = []
                tensor = WireTensor("x", (1,), "u8", b"x", _ipc_release_fn=lambda: released.append(1))
                try:
                    return client.request({"op": "ping"}, [tensor], on_progress=progress)
                finally:
                    self.assertEqual(released, [1])

    def test_aligned_response_and_progress(self):
        first = dict(name="x", dtype="u8", shape=[3], byte_offset=0, byte_len=3)
        second = dict(name="y", dtype="f32", shape=[1], byte_offset=8, byte_len=4)
        reply = frame({"event": "progress"}) + frame({"ok": True, "tensors": [first, second]}, 12)
        result = self.exchange(reply + b"abc.....1234")
        self.assertEqual(result.tensors["x"].data, b"abc")
        self.assertEqual(result.tensors["y"].data, b"1234")
        self.assertEqual(len(result.progress_events), 1)

    def test_invalid_frames_fail_before_body_read(self):
        tensor = dict(name="x", dtype="f32", shape=[2], byte_offset=0, byte_len=8)
        for descriptors in (
            [tensor, dict(tensor, name="y")],
            [dict(tensor, shape=[1])],
            [dict(tensor, byte_offset=-1)],
            [dict(tensor, byte_len=9)],
        ):
            with self.subTest(descriptors=descriptors), self.assertRaises(ValueError):
                self.exchange(frame({"ok": True, "tensors": descriptors}, 8))
        for header, body in [(16 * 1024**2 + 1, 0), (0, 4 * 1024**3 + 1)]:
            with self.assertRaisesRegex(ValueError, "frame limit"):
                self.exchange(struct.pack("<4sIIQ", b"DKSV", 1, header, body))
        with self.assertRaises(EOFError):
            self.exchange(frame({"ok": True, "tensors": [tensor]}, 8) + b"short")

    def test_cancel_and_callback_failure_release_exports(self):
        with self.assertRaises(DinksterCancelledError):
            self.exchange(frame({"cancelled": True, "ok": False}))

        def abort(event):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.exchange(frame({"event": "progress"}), abort)


if __name__ == "__main__":
    unittest.main()
