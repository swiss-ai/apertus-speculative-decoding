import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import regenerate


class NativeHistoryTest(unittest.TestCase):
    def test_only_the_visible_answer_is_passed_to_the_next_user_turn(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return " ".join(map(str, ids))

        second = []

        async def fake_post(session, route, payload):
            self.assertTrue(payload["chat_template_kwargs"]["enable_thinking"])
            if len(payload["messages"]) > 1:
                second.extend(payload["messages"][:-1])
            return {"choices": [{"token_ids": [77, 5, 78, 6], "finish_reason": "stop"}],
                    "prompt_token_ids": [1, 2], "usage": {"prompt_tokens": 2, "completion_tokens": 4}}

        turns = [{"role": "user", "content": "first"}, {"role": "user", "content": "second"}]
        with patch.object(regenerate, "post", fake_post):
            rows = asyncio.run(regenerate.generate(None, "opb-0000000", turns, Tokenizer(), Path("/m"), 77, 78))
        self.assertEqual(second[1], {"role": "assistant", "content": "6"})
        self.assertEqual(rows[0]["input_ids"], [1, 2, 77, 5, 78, 6])
        self.assertEqual(rows[1]["id"], "opb-0000000_gen1")
        self.assertEqual(regenerate.visible([77, 5], Tokenizer(), 77, 78), "")

    def test_resume_rejects_partial_turns_and_ignores_a_torn_final_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attempt-1.jsonl"
            expected = {"opb-0000000": 1, "opb-0000001": 2}
            record = {"primary_id": "opb-0000000", "contract": "A", "rows": [
                {"id": "opb-0000000_gen0", "input_ids": [1, 2, 3], "prompt_tokens": 1,
                 "reasoning_started": True, "reasoning_finished": False, "finish_reason": "length"}]}
            path.write_bytes(json.dumps(record).encode() + b'\n{"primary_id":')
            done, counts = regenerate.read_attempts(path.parent, expected, "A")
            self.assertEqual(done, {"opb-0000000"})
            self.assertEqual(counts["completion_tokens"], 2)
            record["primary_id"] = "opb-0000001"
            record["rows"][0]["id"] = "opb-0000001_gen0"
            (path.parent / "attempt-2.jsonl").write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                regenerate.read_attempts(path.parent, expected, "A")


if __name__ == "__main__":
    unittest.main()
