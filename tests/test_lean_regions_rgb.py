"""Synthetic RGB-only tests. No simulator or model files are required."""
import unittest

import cv2
import numpy as np

from airdive_lean.rgb_regions import RegionSegmenter


class TestRegionSegmenter(unittest.TestCase):
    def setUp(self):
        self.seg = RegionSegmenter()
        self.image = np.full((180, 280, 3), [86, 39, 16], dtype=np.uint8)

    def test_colour_and_spatial_words(self):
        for x in (71, 116, 193):
            self.image[50:75, x:x+25] = (240, 40, 155)
        self.image[117:126, 55:212] = 230
        for side, x in [('left', 71), ('middle',116), ('right',193)]:
            for phrase in ('pink cube', 'magenta block'):
                result = self.seg.segment(self.image, 'the '+side+' '+phrase)
                self.assertTrue(result.found)
                self.assertTrue(result.mask[60, x+12])
                self.assertEqual(result.mask.dtype, np.bool_)
                self.assertEqual(result.mask.shape, self.image.shape[:2])
                self.assertLessEqual(result.box[0], x+3)
                self.assertGreaterEqual(result.box[2], x+22)
                self.assertLess(result.mask.sum(), 800)
        for phrase in ('the white ruler', 'the long white set square', 'white straightedge'):
            result = self.seg.segment(self.image, phrase)
            self.assertTrue(result.found)
            self.assertTrue(result.mask[121, 105])
            self.assertFalse(result.mask[60, 79])

    def test_point_row_then_column_and_in_place_update(self):
        x = self.image
        x[40:65, 186:208] = [25, 180, 12]
        original = x.copy()
        r = self.seg.segment(x, point=[50, 200], min_score=0.)
        self.assertTrue(r.found)
        self.assertTrue(r.mask[50,200])
        self.assertFalse(self.seg.segment(x, point=[200,50]).found)
        self.assertTrue(np.array_equal(original, x))
        r.mask[:] = False
        self.assertTrue(self.seg.segment(x, 'green block').mask[50, 200])
        x[40:65, 186:208] = [18, 17, 230]
        self.assertFalse(self.seg.segment(x, 'green block').found)
        self.assertTrue(self.seg.segment(x, 'blue block').found)

    def test_no_inference_on_uncertain_input(self):
        x = self.image
        x[43:85,100:140] = (219, 27, 13)
        for query in ('not a red block','purple key', 'red and blue cube','', 'a human face'):
            out = self.seg.segment(x, text_prompt=query)
            self.assertFalse(out.found)
            self.assertIsNone(out.box)
            self.assertEqual(out.score, 0.)
            self.assertFalse(out.mask.any())
        self.assertFalse(self.seg.segment(x, 'red block', min_score=1.).found)
        self.assertFalse(self.seg.segment(x, text_prompt='red cube', point=[64, 112]).found)
        for point in ([-2, 0], [0, 1000], [1.4, 1.7], [1]):
            self.assertFalse(self.seg.segment(x, point=point).found)
        with self.assertRaises(ValueError):
            self.seg.segment(x.astype(float), 'red block')
        with self.assertRaises(ValueError):
            self.seg.segment(x, 'red block', min_score=float('nan'))

    def test_buttons_and_pens(self):
        x = self.image
        for center, col in [((60,90),(240, 30, 22)), ((140,90),(250, 40, 10)), ((219,90),(18,21,229))]:
            cv2.circle(x, center, 13, col, -1)
        x[132:140,93:170] = 245
        x[28:34,92:174] = 30
        for key, target in [('left red button',(90,60)), ('red button in the center',(90,140)),
                            ('blue button',(90,219)), ('white pen',(135,141)), ('black pen',(31,130))]:
            result = self.seg.segment(x, key, .2)
            self.assertTrue(result.found,key)
            self.assertTrue(result.mask[target],key)

    def test_bowls(self):
        for center in ((54,103),(148,81),(235,96)):
            cv2.ellipse(self.image,center,(25,17),15,0,360,(234,235,237),-1)
        for prompt,point in [('the bowl on the left',(103,54)),
                             ('the bowl in the middle',(81,148)),
                             ('the bowl on the right',(96,235))]:
            r = self.seg.segment(self.image, prompt)
            self.assertTrue(r.found)
            self.assertTrue(r.mask[point])


if __name__ == '__main__':
    unittest.main()
