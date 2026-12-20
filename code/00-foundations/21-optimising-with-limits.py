# Checks every number in 00-foundations/21-optimising-with-limits.md
# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import check, finish, nudge

check("areas", [x * (10 - x) for x in (1, 2, 3, 4, 5, 6, 7)], [9, 16, 21, 24, 25, 24, 21])
check("gradients at (5, 5)", [[5, 5], [5 * 1, 5 * 1]], [5, 5, 5, 5])
check("gradients at (2, 8)", [8, 2], [8, 2])
check("limit 11", [5.5 * 5.5, 5.5 * 5.5 - 25], [30.25, 5.25])
check("nudge the limit", round((5.005 ** 2 - 25) / 0.01, 1), 5)
check("closest point", [[x * x + (4 - x) ** 2 for x in (0, 1, 2, 3, 4)], 2 * 2], [16, 10, 8, 10, 16, 4])
h = lambda x: (x - 5) ** 2
check("wall at 3", [[h(x) for x in (1, 2, 3)], -2 * (3 - 5)], [16, 9, 4, 4])
check("wall at 3.01", round((h(3) - h(3.01)) / 0.01, 1), 4)
check("wall at 7", [h(5), -2 * (5 - 5)], [0, 0])
check("penalty form", [round((h(x) + 4 * (x - 3)), 4) for x in (2, 3, 4)], [5, 4, 5])
check("check yourself", [max(x * (6 - x) for x in (1, 2, 3, 4, 5))], [9])

finish()
