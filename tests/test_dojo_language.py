"""Pure language checks. No images, model weights or task metadata are needed."""
from unittest import TestCase

from airdive.language import roles as general_roles
from scripts.dojo_language import ordered_stack, roles


class OrderedStackTests(TestCase):
    def test_bottom_to_top_uses_the_first_block_as_the_base(self):
        text = ("stack the blocks from bottom to top in the order of red, orange, and green, "
                "then reset the robot arm.")
        self.assertEqual(ordered_stack(text), ("pick", ["orange block", "red block"]))
        self.assertEqual(roles(text, 1), ("pick", ["green block", "orange block"]))
        self.assertIsNone(ordered_stack(text, 2))
        self.assertEqual(roles(text, 2), (None, []))

    def test_reverse_order_and_arbitrary_lengths(self):
        text = ("Please stack four cubes from the top to the bottom in the following order: "
                "dark blue, ivory, charcoal and lilac.")
        self.assertEqual(ordered_stack(text), ("pick", ["charcoal cube", "lilac cube"]))
        self.assertEqual(ordered_stack(text, 1), ("pick", ["ivory cube", "charcoal cube"]))
        self.assertEqual(ordered_stack(text, 2), ("pick", ["dark blue cube", "ivory cube"]))
        self.assertIsNone(ordered_stack(text, 3))

    def test_direction_can_follow_the_list(self):
        text = "Stack the teal block, the pink block and the gold block from bottom to top."
        self.assertEqual(roles(text), ("pick", ["pink block", "teal block"]))
        self.assertEqual(roles(text, completed=1), ("pick", ["gold block", "pink block"]))
        self.assertEqual(roles("Stack the blocks top-to-bottom: black, white."),
                         ("pick", ["black block", "white block"]))

    def test_ambiguous_and_invalid_sequences_do_not_invent_objects(self):
        for text in ("Stack the blocks from bottom to top.",
                     "Stack the blocks from top to top in the order of red and yellow.",
                     "Stack the blocks from bottom to top in the order of blue, grey, blue.",
                     "Stack the blocks from bottom to top in the order of red,,green.",
                     "Stack the three blocks with different textures.",
                     "Pick up the blue block."):
            with self.subTest(text=text):
                self.assertIsNone(ordered_stack(text))
        self.assertIsNone(ordered_stack("Stack the blocks top-to-bottom: brown and white.", -1))


class GroundingRolesTests(TestCase):
    def test_motion_clauses_are_not_object_labels(self):
        for text in ("Pick up the green cube by 10 cm.",
                     "Pick up the green cube by 10cm, then reset the robot arm.",
                     "Please pick up the green cube by 12.5 centimeters and reset both arms."):
            with self.subTest(text=text):
                self.assertEqual(roles(text), ("lift", ["the green cube"]))
        self.assertEqual(roles("Place the coin into the box, then reset the robot arm."),
                         ("pick", ["the coin", "the box"]))
        self.assertEqual(roles("Press the blue switch and then reset arm."),
                         ("press", ["the blue switch"]))

    def test_generic_fallback_retains_object_details_and_progress(self):
        for text in ("Pick up the cup by the handle.", "Pick up a 10 cm block.",
                     "Press the reset button.", "Put both the pen and the eraser in the box.",
                     "Stack the small red cube on top of the white one.",
                     "Push the parcel toward the exit.", "Reverse their order."):
            with self.subTest(text=text):
                self.assertEqual(roles(text, completed=1), general_roles(text, completed=1))
