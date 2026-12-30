from airmath.canvas import InkCanvas, Stroke
from airmath.segments import group_strokes, is_equals


def _stroke(*points):
    return Stroke([tuple(p) for p in points])


def test_pen_up_separates_symbols():
    strokes = [_stroke((0, 0), (60, 0), (60, 60), (0, 60)),
               _stroke((200, 0), (260, 0), (260, 60), (0 + 200, 60))]
    groups = group_strokes(strokes)
    assert len(groups) == 2


def test_two_strokes_of_a_plus_stay_together():
    strokes = [_stroke((100, 40), (160, 40)), _stroke((130, 10), (130, 70))]
    groups = group_strokes(strokes)
    assert len(groups) == 1


def test_groups_are_ordered_left_to_right():
    strokes = [_stroke((400, 0), (460, 0)), _stroke((100, 0), (160, 0))]
    groups = group_strokes(strokes)
    assert groups[0].bbox[0] < groups[1].bbox[0]


def test_equals_is_recognised_from_two_bars():
    group = group_strokes([_stroke((100, 100), (180, 100)),
                           _stroke((100, 140), (180, 140))])[0]
    assert is_equals(group)


def test_a_digit_is_not_an_equals():
    group = group_strokes([_stroke((0, 0), (60, 0), (60, 60), (0, 60))])[0]
    assert not is_equals(group)


def test_two_separate_dashes_are_not_an_equals():
    # far apart vertically, so not a stacked pair
    group = group_strokes([_stroke((0, 0), (80, 0)), _stroke((0, 300), (80, 300))])[0]
    assert not is_equals(group)


def test_canvas_undo_removes_ink():
    canvas = InkCanvas(200, 200, thickness=4)
    canvas.pen_down(10, 10)
    canvas.pen_move(100, 10)
    canvas.pen_up()
    assert canvas.ink.sum() > 0
    canvas.undo()
    assert canvas.ink.sum() == 0
