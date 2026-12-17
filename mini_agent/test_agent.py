"""Run with: python -m unittest mini_agent/test_agent.py"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import agent  # noqa: E402


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        agent.MEMORY_FILE = Path(self.tmp.name) / "memory.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_arithmetic(self):
        self.assertEqual(agent.Agent().run("what is (12 * 7) + 5"), "89")
        self.assertEqual(agent.Agent().run("calculate 10 divided by 4"), "2.5")

    def test_calculator_rejects_code(self):
        self.assertTrue(agent.Agent().run("what is __import__('os')").startswith("Sorry"))
        with self.assertRaises(ValueError):
            agent.calculator("__import__('os')")

    def test_convert(self):
        self.assertEqual(agent.Agent().run("convert 10 km to miles"), "6.214 miles")
        self.assertEqual(agent.Agent().run("convert 100 c to f"), "212.00 f")

    def test_memory(self):
        agent.Agent().run("remember that the lab is due friday")
        self.assertEqual(agent.Agent().run("what do you remember"), "the lab is due friday")

    def test_percentage(self):
        self.assertEqual(agent.Agent().run("what is 15% of 80"), "12.0")

    def test_multi_step(self):
        answer = agent.Agent().run("what is 2 + 3 then convert 5 kg to lb")
        self.assertEqual(answer, "5 | 11.023 lb")

    def test_forget(self):
        agent.Agent().run("remember that tests are fun")
        agent.Agent().run("forget everything")
        self.assertEqual(agent.Agent().run("what do you remember"), "nothing yet")

    def test_average(self):
        self.assertEqual(agent.Agent().run("average of 3, 4 and 8"), "5.0")
        self.assertEqual(agent.Agent().run("mean of -2 and 2.5"), "0.25")

    def test_list_tools(self):
        answer = agent.Agent().run("what can you do")
        for name in agent.TOOLS:
            self.assertIn(name, answer)

    def test_unknown_task(self):
        bot = agent.Agent()
        bot.run("tell me a joke")
        self.assertIn("Thought: No tool fits, so I answer directly.", bot.trace)


if __name__ == "__main__":
    unittest.main()
