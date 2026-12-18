"""Animated exercise figures (pure SVG + SMIL, no GIF files).

A small 2-D "rig": a side-view person made of rounded segments (torso, head, arm, two legs with
thigh, shin and foot). Each exercise is a list of key poses; every joint angle is animated between
the poses with eased timing, so the movement loops smoothly in the browser at any size.

Angles are in degrees, absolute, screen convention: 0 = pointing right, 90 = down, -90 = up, 180 = left.
"""

L = dict(torso=33, upper=15, fore=14, thigh=24, shin=23, foot=9)
SKIN, HAIR, SHIRT, PANTS, ACTIVE, SHOE = "#f1c19d", "#3b2a20", "#1b64be", "#34495e", "#f57c00", "#263238"
FLOOR_Y = 99
EASE = ".45 0 .55 1"


def _rel(pose, child, parent):
    return pose[child] - pose[parent]


def _anim_rot(values, times, dur):
    v = ";".join(f"{a:.1f}" for a in values)
    splines = ";".join([EASE] * (len(values) - 1))
    return (f"<animateTransform attributeName='transform' type='rotate' values='{v}' keyTimes='{times}' "
            f"calcMode='spline' keySplines='{splines}' dur='{dur}s' repeatCount='indefinite'/>")


def _anim_move(points, times, dur):
    v = ";".join(f"{x:.1f} {y:.1f}" for x, y in points)
    splines = ";".join([EASE] * (len(points) - 1))
    return (f"<animateTransform attributeName='transform' type='translate' values='{v}' keyTimes='{times}' "
            f"calcMode='spline' keySplines='{splines}' dur='{dur}s' repeatCount='indefinite'/>")


def _seg(length, colour, width):
    return (f"<line x1='0' y1='0' x2='{length}' y2='0' stroke='{colour}' stroke-width='{width}' "
            f"stroke-linecap='round'/>")


def _joint(poses, key, parent, times, dur, inner):
    """A group rotated by the joint angle (relative to its parent), animated over the key poses."""
    rel = [p[key] - (p[parent] if parent else 0) for p in poses]
    if max(rel) - min(rel) < 0.05:
        return f"<g transform='rotate({rel[0]:.1f})'>{inner}</g>"
    return f"<g transform='rotate({rel[0]:.1f})'>{_anim_rot(rel, times, dur)}{inner}</g>"


def _leg(poses, side, colour, times, dur):
    foot = _joint(poses, f"{side}_foot", f"{side}_shin", times, dur, _seg(L["foot"], SHOE, 6))
    shin = _joint(poses, f"{side}_shin", f"{side}_thigh", times, dur,
                  _seg(L["shin"], colour, 8) + f"<g transform='translate({L['shin']} 0)'>{foot}</g>")
    return _joint(poses, f"{side}_thigh", None, times, dur,
                  _seg(L["thigh"], colour, 9.5) + f"<g transform='translate({L['thigh']} 0)'>{shin}</g>")


def _arm(poses, times, dur):
    fore = _joint(poses, "fore", "upper", times, dur,
                  _seg(L["fore"], SKIN, 5.5) + f"<circle cx='{L['fore']}' cy='0' r='3.2' fill='{SKIN}'/>")
    return _joint(poses, "upper", "torso", times, dur,
                  _seg(L["upper"], SHIRT, 6.5) + f"<g transform='translate({L['upper']} 0)'>{fore}</g>")


def _head(poses, times, dur):
    # head sits on the end of the torso; drawn so that it always stays upright-ish relative to the torso
    return (f"<g transform='translate({L['torso'] + 9} 0)'>"
            f"<circle r='7.5' fill='{SKIN}'/>"
            f"<path d='M -7.5 0 A 7.5 7.5 0 0 1 7.5 0 Z' fill='{HAIR}'/>"
            f"<circle cx='2' cy='3.8' r='1.1' fill='{HAIR}'/></g>")


def figure(poses, hips, dur=3.2, times=None, props="", view="16 -12 128 118"):
    """poses: list of dicts with torso, upper, fore, a_thigh/a_shin/a_foot (still leg) and
    b_thigh/b_shin/b_foot (moving leg, drawn in orange). hips: list of (x, y) root positions."""
    n = len(poses)
    times = times or ";".join(f"{i / (n - 1):.3f}" for i in range(n))
    torso = _joint(poses, "torso", None, times, dur,
                   _seg(L["torso"], SHIRT, 11) + _head(poses, times, dur) +
                   f"<g transform='translate({L['torso'] - 3} 0)'>{_arm(poses, times, dur)}</g>")
    root_static = f"translate({hips[0][0]} {hips[0][1]})"
    move = _anim_move(hips, times, dur) if len(set(hips)) > 1 else ""
    body = (f"<g transform='{root_static}'>{move}"
            f"{_leg(poses, 'a', PANTS, times, dur)}{torso}{_leg(poses, 'b', ACTIVE, times, dur)}</g>")
    return (f"<svg viewBox='{view}' preserveAspectRatio='xMidYMid meet' xmlns='http://www.w3.org/2000/svg' class='ex-svg'>"
            f"<line x1='6' y1='{FLOOR_Y + 3}' x2='154' y2='{FLOOR_Y + 3}' stroke='#9fb3c8' stroke-width='2' stroke-linecap='round'/>"
            f"{props}{body}</svg>")


# ---------------------------------------------------------------- props
def _mat(x0=18, x1=146):
    return f"<rect x='{x0}' y='{FLOOR_Y - 1}' width='{x1 - x0}' height='4' rx='2' fill='#7fb3e6' opacity='.55'/>"


def _chair(x, facing_right=True):
    # seat at y 74, back post on the far side
    bx = x if facing_right else x + 26
    return (f"<g stroke='#8d6e63' stroke-width='3.2' stroke-linecap='round' fill='none'>"
            f"<line x1='{x}' y1='76' x2='{x + 26}' y2='76'/><line x1='{x + 2}' y1='76' x2='{x + 2}' y2='{FLOOR_Y + 2}'/>"
            f"<line x1='{x + 24}' y1='76' x2='{x + 24}' y2='{FLOOR_Y + 2}'/><line x1='{bx}' y1='40' x2='{bx}' y2='76'/></g>")


def _towel(x):
    return f"<ellipse cx='{x}' cy='{FLOOR_Y - 4}' rx='6' ry='4' fill='#cfd8dc'/>"


def _pose(**k):
    base = dict(torso=180, upper=8, fore=4, a_thigh=0, a_shin=0, a_foot=-90, b_thigh=0, b_shin=0, b_foot=-90)
    base.update(k)
    return base


LYING_HIP = (78, FLOOR_Y - 8)
LYING_VIEW = "8 44 150 64"

FIGURES = {
    # thigh tightening: knee over a rolled towel presses down, toes pull up
    "quad_set": figure(
        [_pose(b_thigh=-7, b_shin=7, b_foot=-80), _pose(b_thigh=0, b_shin=0, b_foot=-105),
         _pose(b_thigh=0, b_shin=0, b_foot=-105), _pose(b_thigh=-7, b_shin=7, b_foot=-80)],
        [LYING_HIP] * 4, dur=3.6, times="0;0.3;0.7;1", props=_mat() + _towel(100) +
        "<ellipse cx='90' cy='91' rx='15' ry='8' fill='#ffb74d'><animate attributeName='opacity' values='0;.75;.75;0' "
        "keyTimes='0;0.3;0.7;1' dur='3.6s' repeatCount='indefinite'/></ellipse>", view=LYING_VIEW),
    # straight leg raise: other knee bent, straight leg lifts to knee height
    "slr": figure(
        [_pose(a_thigh=-52, a_shin=52, a_foot=0), _pose(a_thigh=-52, a_shin=52, a_foot=0, b_thigh=-38, b_shin=-38, b_foot=-128),
         _pose(a_thigh=-52, a_shin=52, a_foot=0, b_thigh=-38, b_shin=-38, b_foot=-128), _pose(a_thigh=-52, a_shin=52, a_foot=0)],
        [LYING_HIP] * 4, dur=3.6, times="0;0.35;0.65;1", props=_mat(), view=LYING_VIEW),
    # heel slides: heel stays on the mat, knee bends and straightens
    "heel_slide": figure(
        [_pose(), _pose(b_thigh=-56, b_shin=56, b_foot=-10), _pose()],
        [LYING_HIP] * 3, dur=3.2, props=_mat(), view=LYING_VIEW),
    # seated knee straightening
    "seated_ext": figure(
        [_pose(torso=-96, upper=78, fore=12, a_thigh=0, a_shin=90, a_foot=0, b_thigh=0, b_shin=90, b_foot=0),
         _pose(torso=-96, upper=78, fore=12, a_thigh=0, a_shin=90, a_foot=0, b_thigh=-4, b_shin=-4, b_foot=-95),
         _pose(torso=-96, upper=78, fore=12, a_thigh=0, a_shin=90, a_foot=0, b_thigh=-4, b_shin=-4, b_foot=-95),
         _pose(torso=-96, upper=78, fore=12, a_thigh=0, a_shin=90, a_foot=0, b_thigh=0, b_shin=90, b_foot=0)],
        [(52, 73)] * 4, dur=3.6, times="0;0.35;0.65;1", props=_chair(40, True)),
    # mini squat holding the back of a chair
    "mini_squat": figure(
        [_pose(torso=-90, upper=40, fore=18, a_thigh=90, a_shin=90, a_foot=0, b_thigh=90, b_shin=90, b_foot=0),
         _pose(torso=-78, upper=28, fore=6, a_thigh=52, a_shin=122, a_foot=0, b_thigh=52, b_shin=122, b_foot=0),
         _pose(torso=-90, upper=40, fore=18, a_thigh=90, a_shin=90, a_foot=0, b_thigh=90, b_shin=90, b_foot=0)],
        [(62, FLOOR_Y - 47), (57, FLOOR_Y - 38), (62, FLOOR_Y - 47)], dur=3.0, props=_chair(92, False)),
    # calf raises holding the back of a chair
    "calf_raise": figure(
        [_pose(torso=-90, upper=40, fore=18, a_thigh=90, a_shin=90, a_foot=0, b_thigh=90, b_shin=90, b_foot=0),
         _pose(torso=-90, upper=46, fore=24, a_thigh=90, a_shin=90, a_foot=42, b_thigh=90, b_shin=90, b_foot=42),
         _pose(torso=-90, upper=46, fore=24, a_thigh=90, a_shin=90, a_foot=42, b_thigh=90, b_shin=90, b_foot=42),
         _pose(torso=-90, upper=40, fore=18, a_thigh=90, a_shin=90, a_foot=0, b_thigh=90, b_shin=90, b_foot=0)],
        [(62, FLOOR_Y - 47), (62, FLOOR_Y - 53), (62, FLOOR_Y - 53), (62, FLOOR_Y - 47)],
        dur=2.8, times="0;0.35;0.6;1", props=_chair(92, False)),
    # sit to stand from a firm chair
    "sit_stand": figure(
        [_pose(torso=-96, upper=78, fore=12, a_thigh=0, a_shin=90, a_foot=0, b_thigh=0, b_shin=90, b_foot=0),
         _pose(torso=-45, upper=40, fore=20, a_thigh=28, a_shin=108, a_foot=0, b_thigh=28, b_shin=108, b_foot=0),
         _pose(torso=-90, upper=88, fore=92, a_thigh=90, a_shin=90, a_foot=0, b_thigh=90, b_shin=90, b_foot=0),
         _pose(torso=-90, upper=88, fore=92, a_thigh=90, a_shin=90, a_foot=0, b_thigh=90, b_shin=90, b_foot=0),
         _pose(torso=-45, upper=40, fore=20, a_thigh=28, a_shin=108, a_foot=0, b_thigh=28, b_shin=108, b_foot=0),
         _pose(torso=-96, upper=78, fore=12, a_thigh=0, a_shin=90, a_foot=0, b_thigh=0, b_shin=90, b_foot=0)],
        [(52, 73), (55, 66), (76, FLOOR_Y - 47), (76, FLOOR_Y - 47), (55, 66), (52, 73)],
        dur=4.4, times="0;0.2;0.4;0.6;0.8;1", props=_chair(40, True)),
    # walking in place
    "walk": figure(
        [_pose(torso=-86, upper=110, fore=70, a_thigh=68, a_shin=90, a_foot=0, b_thigh=112, b_shin=135, b_foot=20),
         _pose(torso=-86, upper=70, fore=40, a_thigh=112, a_shin=135, a_foot=20, b_thigh=68, b_shin=90, b_foot=0),
         _pose(torso=-86, upper=110, fore=70, a_thigh=68, a_shin=90, a_foot=0, b_thigh=112, b_shin=135, b_foot=20)],
        [(80, FLOOR_Y - 46), (80, FLOOR_Y - 46), (80, FLOOR_Y - 46)], dur=1.6),
    # ankle pumps: toes point away, then pull towards you
    "ankle_pump": figure(
        [_pose(b_foot=-50), _pose(b_foot=-125), _pose(b_foot=-50)],
        [LYING_HIP] * 3, dur=1.8, props=_mat(), view=LYING_VIEW),
}
