"""Use the visible neck of tall narrow containers. Keep orientation and gripper timing fixed."""
import numpy as np
from airdive_v3.groceries import grasp_offset

def contact_height(height,width):
    if np.isfinite(width).all() and .125 < height < .185 and .02 < min(width) < .048 and max(width) < .08:
        return height - .021
    return height * .54


def carry(servo, obj, basket, base, offset, attempt, neighbours):
    adjustment = grasp_offset(obj, neighbours)
    p = obj["xy"] + adjustment
    height = obj["height"]
    width = obj["size"]
    yaw = np.pi/2 if width[0] < .8*width[1] else 0.
    if obj["name"] in ("salad dressing", "ketchup", "bbq sauce"):
        yaw = 0.
    # Pinch tall cartons above the centre of mass. Descend less on a thin packet.
    pinch = max(.012, height * (.64 if height > .11 else .56)) - .003*attempt
    if height < .052:
        # A thin box seen on a raised surface needs room under the fingers.
        pinch = max(.012, height - .007) - .003*attempt
    if height > .125 and min(width) < .048:
        pinch = contact_height(height, width)
    safe = max(.275, basket["height"] + pinch + .065)
    q = basket["xy"] + offset + adjustment
    def move(name, xy, h, opening, dwell=0, tol=.008, limit=38):
        servo.move("right", np.r_[xy, base+h], opening, yaw, name,
                   dwell=dwell, tolerance=tol, limit=limit)
    move("approach", p, max(.195, height+.08), 1.)
    move("lower", p, pinch, 1., tol=.004, limit=25)
    move("grasp", p, pinch, 0., 12, limit=16)
    move("test lift", p, pinch+.047, 0., 4)
    if servo.done:
        return True
    if servo.env.proprio()["right"].opening < .11:
        move("empty grip", p, height+.13, 1., 9)
        move("recover view", np.array([-.305, 0.]), .275, 1.)
        return False
    move("lift", p, safe, 0.)
    if servo.done:
        return True
    if servo.env.proprio()["right"].opening < .11:
        move("lost grip", p, safe, 1., 9)
        return False
    move("transport", q, safe, 0., tol=.006, limit=48)
    move("place", q, max(.175, basket["height"]+pinch+.014), 0., tol=.005)
    move("release", q, max(.175, basket["height"]+pinch+.014), 1., dwell=13)
    move("retract", q, safe+.03, 1., dwell=5)
    return True


