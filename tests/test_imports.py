"""Dependency-free import smoke tests for the local FlowRL package."""

import importlib
import unittest


class ImportTests(unittest.TestCase):
    def test_pure_python_modules_import(self) -> None:
        modules = (
            "flowrl",
            "flowrl.runtime",
            "flowrl.runtime.sync_separated_trainer",
            "flowrl.runtime.main_sync_grpo",
        )
        for module in modules:
            with self.subTest(module=module):
                importlib.import_module(module)


if __name__ == "__main__":
    unittest.main()
