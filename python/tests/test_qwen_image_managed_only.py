"""Qwen-Image stages load only under a managed grant.

Runs without the native library: `PYTHONPATH=python python -m unittest discover -s python/tests`.
"""

import unittest
from unittest import mock

from dinkster_runtime import qwen_image


class MissingGrant(unittest.TestCase):
    def test_each_stage_refuses_a_caller_without_a_grant_by_name_before_reading_the_library(self):
        # The runtime exports no load of either stage for a caller without a grant, so
        # reaching the library could only end in a failed symbol lookup.
        loads = {
            "DinksterQwenImageTextEncoder": lambda: qwen_image.DinksterQwenImageTextEncoder(
                mock.Mock(), "qwen.safetensors", grant=None
            ),
            "DinksterQwenImageSampler": lambda: qwen_image.DinksterQwenImageSampler(
                "qwen.safetensors", backends=(), grant=None
            ),
        }
        with mock.patch.object(qwen_image, "_ffi", side_effect=AssertionError("read the library")):
            for stage, load in loads.items():
                with self.subTest(stage), self.assertRaisesRegex(
                    RuntimeError, f"^{stage} loads only under a managed grant"
                ):
                    load()


if __name__ == "__main__":
    unittest.main()
