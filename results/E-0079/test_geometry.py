import unittest
from prepare import geometry


class GeometryTests(unittest.TestCase):
    def test_border_d4_and_road_extent(self):
        grid = ["A.B", ".#.", "..."]
        framed = ["#####", *["#"+line+"#" for line in grid], "#####"]
        self.assertEqual(geometry(grid), geometry(framed))
        asymmetric = ["A..B", ".#..", "...#"]
        rotated = ["".join(row) for row in zip(*asymmetric[::-1])]
        self.assertEqual(geometry(asymmetric), geometry(rotated))
        self.assertEqual(geometry(asymmetric), geometry(asymmetric[::-1]))
        self.assertNotEqual(geometry(grid), geometry(["A..B", ".#..", "...."]))


if __name__ == "__main__":
    unittest.main()
