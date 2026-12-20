"""Offline checks for the zoom geometry and parsing. Run: python -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import common as K  # noqa: E402


class ZoomTests(unittest.TestCase):
    def test_parse_zoom_and_answer(self):
        text = '<reasoning>x</reasoning>\n<zoom image="0">0.10,0.20,0.30,0.40</zoom>'
        self.assertEqual(K.parse_zoom(text), [(0, [0.1, 0.2, 0.3, 0.4])])
        self.assertEqual(K.parse_answer("blah\nAnswer: mouse bite"), "mouse bite")
        self.assertIsNone(K.parse_answer("no answer here"))

    def test_to_absolute_maps_crop_back_to_board(self):
        regions = {0: (0.0, 0.0, 1.0, 1.0), 1: (0.5, 0.5, 1.0, 1.0)}
        self.assertEqual(K.to_absolute(regions, 0, [0.1, 0.2, 0.3, 0.4]), [0.1, 0.2, 0.3, 0.4])
        absb = K.to_absolute(regions, 1, [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(absb, [0.5, 0.5, 1.0, 1.0])

    def test_iog(self):
        gt = [0.2, 0.2, 0.4, 0.4]
        self.assertAlmostEqual(K.iog([0.2, 0.2, 0.4, 0.4], gt), 1.0)
        self.assertAlmostEqual(K.iog([0.0, 0.0, 0.3, 0.4], gt), 0.5)   # half of gt covered in x
        self.assertEqual(K.iog([0.5, 0.5, 0.6, 0.6], gt), 0.0)

    def test_hit_threshold(self):
        gt = [0.2, 0.2, 0.4, 0.4]
        self.assertTrue(K.hit([[0.19, 0.19, 0.41, 0.41]], [gt]))     # covers all of gt
        self.assertFalse(K.hit([[0.0, 0.0, 0.3, 0.4]], [gt]))        # only half covered

    def test_render_turn(self):
        t = {"reasoning": "look left", "zoom": {"image_id": 0, "box": [0.1, 0.2, 0.3, 0.4]}}
        self.assertIn('<zoom image="0">0.100,0.200,0.300,0.400</zoom>', K.render_turn(t))
        done = {"reasoning": "done", "zoom": None, "answer": "B"}
        self.assertTrue(K.render_turn(done).endswith("Answer: B"))

    def test_format_covers_every_turn(self):
        zoom = '<reasoning>a</reasoning>\n<zoom image="0">0.1,0.1,0.5,0.5</zoom>'
        done = "<reasoning>b</reasoning>\nAnswer: A"
        self.assertTrue(K.format_ok([zoom, done]))
        self.assertTrue(K.format_ok([done]))
        self.assertFalse(K.format_ok([zoom, "Answer: A"]))
        self.assertFalse(K.format_ok([zoom]))
        self.assertFalse(K.format_ok(["B"]))

    def test_student_prompt_drops_the_bare_letter_request(self):
        p = K.student_prompt("Q?\n(A) x\n" + K.DIRECT)
        self.assertNotIn("directly", p)
        self.assertIn("<zoom image=", p)


if __name__ == "__main__":
    unittest.main()
