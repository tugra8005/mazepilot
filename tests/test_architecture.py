import subprocess
import sys


def test_core_needs_neither_gazebo_nor_torch():
    code = ("import sys, mazepilot.flight, mazepilot.observers, mazepilot.policies, mazepilot.episode, mazepilot.world;"
            "assert not {'torch', 'transformers', 'gz'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)
