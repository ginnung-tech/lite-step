"""An ordinary sibling overlap followed by an explicit far-face trim.

The plane is resolved in metres just before displacement. Never estimate an
exit face from a padded bound or from the envelope of a compound cutter.
"""
import numpy as np

from lite_step.compiler.extent import convex_solid_obb
from lite_step.models import Beam, Box, HalfSpace, Point, Sweep


def declare(previous, elements, target, retain):
    if len(elements) != 1 or retain not in ("start", "end"):
        raise ValueError('carve="cut" requires one cutter and retain="start" or "end"')
    if not any(target is e for e in previous) or not target.name:
        raise ValueError('carve="cut" requires a named earlier target on this storey')
    cutter = elements[0]
    if cutter is target or cutter._end_cut:
        raise ValueError('carve="cut" requires a distinct, unused cutter')
    cutter._end_cut = (target.name, retain)


def _body(member):
    if isinstance(member, Beam) and len(member._elements) == 1:
        member = member._elements[0]
    if not isinstance(member, (Box, Sweep)) or member._cuts or member._clips:
        raise ValueError("use one uncut Box or straight rectangular Sweep per member")
    return member


def _bounds(body):
    if isinstance(body, Sweep):
        from lite_step.ifc.geometry import VERTICAL_SEGMENT_DZ
        if len(body.path or ()) != 2:
            raise ValueError("a straight sweep is required")
        p, q = body.path
        d = np.array([q.x - p.x, q.y - p.y, q.z - p.z])
        if abs(d[2]) > VERTICAL_SEGMENT_DZ * np.linalg.norm(d):
            raise ValueError("a near-vertical sweep has no unambiguous section frame")
    box = convex_solid_obb(body, 1000)
    if box is None:
        raise ValueError("no exact planar rectangular faces")
    return box


def _plane(target, cutter, retain):
    centre, axes, half = _bounds(target)
    axis = 0
    direction = axes[0]
    if isinstance(target, Box):
        axis = int(half.argmax())
        if np.count_nonzero(half == half[axis]) != 1:
            raise ValueError("a box target needs one longest axis")
        attr = "xyz"[axis]
        sign = 1 if getattr(target.end, attr) > getattr(target.start, attr) else -1
        direction = axes[axis] * sign
    if retain == "end":
        direction = -direction
    length = 2 * half[axis]
    start = centre - direction * half[axis]
    origin, basis, widths = _bounds(cutter)
    # Intersect the finite centreline with the three pairs of face planes.
    enter, exits = -np.inf, []
    for pos, velocity, normal, width in zip(basis @ (start - origin), basis @ direction, basis, widths):
        if abs(velocity) < 1e-12:
            if abs(pos) >= width - 1e-6:
                raise ValueError("centreline misses or grazes cutter")
            continue
        a, b = (-width - pos) / velocity, (width - pos) / velocity
        enter = max(enter, min(a, b))
        exits.append((max(a, b), normal * np.sign(velocity)))
    distance, normal = min(exits, key=lambda hit: hit[0])
    if enter <= 1e-6 or distance <= enter + 1e-6 or distance >= length - 1e-6:
        raise ValueError("both ends must lie outside and the centreline must cross the cutter")
    if sum(abs(t - distance) <= 1e-6 for t, _ in exits) != 1:
        raise ValueError("ambiguous exit on a cutter edge")
    x, y, z = start + distance * direction
    # The normal points into the discarded half. Coordinates are already metres.
    return HalfSpace.model_construct(origin=Point.model_construct(x=float(x), y=float(y), z=float(z)),
                                     normal=tuple(map(float, normal)), overrun=0.0)


def plan_end_cuts(project):
    from .displacement import DisplacementError

    planned, used = [], set()
    for storey in project.storeys:
        for i, member in enumerate(storey.elements):
            spec = getattr(member, "_end_cut", None)
            if not spec:
                continue
            name, retain = spec
            try:
                matches = [e for e in storey.elements[:i] if e.name == name]
                if len(matches) != 1:
                    raise ValueError("missing or ambiguous earlier target")
                target, cutter = _body(matches[0]), _body(member)
                if id(target) in used:
                    raise ValueError("multiple trims on one member are unsupported")
                planned.append((target, cutter, _plane(target, cutter, retain)))
                used.add(id(target))
            except ValueError as exc:
                raise DisplacementError(f'carve="cut" {name!r} by {member.name!r}: {exc}') from exc
    return planned
