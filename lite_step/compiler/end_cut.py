"""An ordinary sibling overlap followed by an explicit far-face trim.

The plane is resolved in metres just before displacement. Never estimate an
exit face from a padded bound or from the envelope of a compound cutter.
"""
import numpy as np

from lite_step.compiler.extent import convex_solid_obb
from lite_step.models import Bar, Box, HalfSpace, Mesh, Pipe, Point, Sweep


def declare(previous, elements, target, retain, cut_axis=None):
    if len(elements) != 1 or retain not in ("start", "end"):
        raise ValueError('carve="cut" requires one cutter and retain="start" or "end"')
    if not any(target is e for e in previous) or not target.name:
        raise ValueError('carve="cut" requires a named earlier target on this storey')
    cutter = elements[0]
    if cutter is target or cutter._end_cut:
        raise ValueError('carve="cut" requires a distinct, unused cutter')
    if cut_axis is not None and (not isinstance(cut_axis, (list, tuple)) or len(cut_axis) != 2
                                 or not all(isinstance(p, Point) for p in cut_axis)):
        raise ValueError("cut_axis requires two Points in authored millimetres")
    axis = tuple(tuple(_xyz(p) / 1000) for p in (cut_axis or ()))
    cutter._end_cut = (target.name, retain, axis)


def _xyz(p):
    return np.array([p.x, p.y, p.z], dtype=float)


def _bodies(member):
    from .composite_clip import iter_parts
    bodies = list(iter_parts(member))
    if not bodies:
        raise ValueError("member has no solid geometry")
    for body in bodies:
        part = body
        while part is not None:
            if (getattr(part, "_no_carve", False) or getattr(part, "placement", None) is not None
                    or getattr(part, "_anchor_resolved", False) or getattr(part, "_anchor_spec", None) is not None):
                raise ValueError("cut members must share a frame and permit displacement")
            if part is member:
                break
            part = getattr(part, "_parent", None)
        if isinstance(body, Mesh):
            from manifold3d import Manifold, Mesh as Triangles
            from .displacement import _occupant_mesh
            v, f = _occupant_mesh(body)
            mesh = Manifold(Triangles(vert_properties=v.astype(np.float32), tri_verts=f))
            if mesh.is_empty() or mesh.volume() <= 0:
                raise ValueError("expected a closed, outward-oriented mesh")
    return bodies


def _path(targets, axis):
    if axis:
        return np.array(axis)
    if len(targets) != 1:
        raise ValueError("compound targets need cut_axis=(start, end)")
    target = targets[0]
    if isinstance(target, Box):
        a, b = _xyz(target.start), _xyz(target.end)
        delta = np.abs(b - a)
        if np.count_nonzero(delta == delta.max()) != 1:
            raise ValueError("a box target needs one longest axis or cut_axis")
        i = delta.argmax()
        path = np.tile((a + b) / 2, (2, 1))
        path[:, i] = a[i], b[i]
        return path
    if getattr(target, "path", None):
        return np.array([_xyz(p) for p in target.path])
    if getattr(target, "start", None) and getattr(target, "end", None):
        return np.array([_xyz(target.start), _xyz(target.end)])
    raise ValueError("supply cut_axis=(start, end) for a target without a path")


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


def _rect_hits(box, start, direction):
    origin, basis, widths = box
    enter, exits = -np.inf, []
    for pos, velocity, normal, width in zip(basis @ (start - origin), basis @ direction, basis, widths):
        if abs(velocity) < 1e-12:
            if abs(pos) >= width - EPS:
                return []
            continue
        a, b = (-width - pos) / velocity, (width - pos) / velocity
        enter = max(enter, min(a, b))
        exits.append((max(a, b), normal * np.sign(velocity)))
    distance, normal = min(exits, key=lambda hit: hit[0])
    if distance <= enter + EPS:
        return []
    if sum(abs(t - distance) <= EPS for t, _ in exits) != 1:
        normal = None
    return [(enter, -direction), (distance, normal)]


EPS = 1e-7


def _cylinder_hits(body, start, direction):
    """Intersect the infinite cylinder and its two cap planes, keeping the exact tangent."""
    a, b = map(_xyz, body.path)
    radius = body.radius if isinstance(body, Pipe) else body.diameter / 2
    height = np.linalg.norm(b - a)
    axis = (b - a) / height
    z = (start - a) @ axis
    dz = direction @ axis
    offset = start - a - z * axis
    radial = direction - dz * axis
    enter, leave = -np.inf, np.inf
    normal = None
    if abs(dz) < 1e-12:
        if not EPS < z < height - EPS:
            return []
    else:
        enter, leave = sorted((-z / dz, (height - z) / dz))
        normal = axis * np.sign(dz)
    speed2 = radial @ radial
    if speed2 < 1e-20:
        if np.linalg.norm(offset) >= radius - EPS:
            return []
    else:
        closest = -(offset @ radial) / speed2
        remainder = radius**2 - np.linalg.norm(offset + closest * radial)**2
        if remainder <= EPS**2:
            return []
        half = np.sqrt(remainder / speed2)
        enter = max(enter, closest - half)
        side = closest + half
        if abs(side - leave) < EPS:
            normal = None
        elif side < leave:
            leave = side
            normal = (offset + side * radial) / radius
    return [] if leave <= enter + EPS else [(enter, -direction), (leave, normal)]


def _modified(body):
    return any(getattr(body, k, None) for k in ("_cuts", "_adds", "_intersects", "_clips"))


def _facets(body):
    from .displacement import _occupant_mesh
    if _modified(body) and not isinstance(body, Mesh):
        from lite_step.ifc.generator import tessellate_solid_to_mesh
        result = tessellate_solid_to_mesh(body)
        if result is None:
            raise ValueError("could not resolve cutter booleans")
        vertices, faces = result
    elif _modified(body):
        from .displacement import _carve_mesh_host
        from lite_step.models.elements import detached_copy
        resolved = detached_copy(body, name=None)
        _carve_mesh_host(resolved, resolved._cuts)
        vertices, faces = _occupant_mesh(resolved)
    else:
        vertices, faces = _occupant_mesh(body)
    tri = vertices[faces]
    return tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]


def _triangle_hits(facets, start, direction):
    """Two-sided Moller-Trumbore. Shared triangle boundaries count once."""
    base, u, v = facets
    h = np.cross(direction, v)

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    det = dot(u, h)
    mask = abs(det) > 1e-14
    offset = start - base[mask]
    cross = np.cross(offset, u[mask])
    x = dot(offset, h[mask]) / det[mask]
    y = (cross @ direction) / det[mask]
    inside = (x >= -1e-8) & (y >= -1e-8) & (x + y <= 1 + 1e-8)
    distance = dot(v[mask], cross) / det[mask]
    normals = np.cross(u[mask][inside], v[mask][inside])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    groups = []
    for t, n in sorted(zip(distance[inside], normals), key=lambda item: item[0]):
        if not groups or t - groups[-1][0] > EPS:
            groups.append((t, []))
        groups[-1][1].append(n)
    hits = []
    for t, ns in groups:
        if any(n @ direction > 0 for n in ns) and any(n @ direction < 0 for n in ns):
            continue  # touches a ridge and stays on the same side
        # A tessellated smooth surface can meet the ray on a shared edge.
        n = np.mean(np.unique(np.round(ns, 12), axis=0), axis=0)
        n /= np.linalg.norm(n)
        normal = n * np.sign(n @ direction) if all(a @ n > 0.99 for a in ns) else None
        hits.append((t, normal))
    return hits


def _plane(path, cutters):
    # A finite path must start and finish outside. For a hollow profile or
    # several disjoint parts, discard beyond the last exit along that path.
    sources = []
    for body in cutters:
        if isinstance(body, (Pipe, Bar)) and len(body.path) == 2 and not _modified(body):
            sources.append((_cylinder_hits, body))
            continue
        try:
            bounds = _bounds(body) if isinstance(body, (Box, Sweep)) and not _modified(body) else None
        except ValueError:
            bounds = None
        sources.append((_rect_hits, bounds) if bounds is not None else (_triangle_hits, _facets(body)))
    exits = []
    total = 0.0
    for segment, (p, q) in enumerate(zip(path, path[1:])):
        length = np.linalg.norm(q - p)
        if length <= EPS:
            raise ValueError("zero-length cut axis segment")
        direction = (q - p) / length
        for intersect, data in sources:
            hits = intersect(data, p, direction)
            if len(hits) % 2:
                raise ValueError("ambiguous centreline crossing; shift cut_axis away from tangency")
            for (a, _), (b, normal) in zip(hits[::2], hits[1::2]):
                if b <= EPS or a >= length - EPS:
                    continue
                if (total == 0 and a <= EPS) or (segment == len(path) - 2 and b >= length - EPS):
                    raise ValueError("both ends must lie outside the centreline crossing")
                if b <= length + EPS:
                    exits.append((total + b, p + b * direction, normal))
        total += length
    if not exits:
        raise ValueError("centreline misses or grazes cutter")
    last, point, normal = max(exits, key=lambda hit: hit[0])
    if normal is None or any(n is None or n @ normal < 0.999999 for t, _, n in exits if last - t < EPS):
        raise ValueError("ambiguous exit on a cutter edge; shift cut_axis")
    if (path[0] - point) @ normal >= -EPS or (path[-1] - point) @ normal <= EPS:
        raise ValueError("exit plane does not separate the two ends")
    return HalfSpace.model_construct(origin=Point.model_construct(**dict(zip("xyz", map(float, point)))),
                                     normal=tuple(map(float, normal)), overrun=0.0)


def plan_end_cuts(project):
    from .displacement import DisplacementError

    planned = []
    for storey in project.storeys:
        for i, member in enumerate(storey.elements):
            spec = getattr(member, "_end_cut", None)
            if not spec:
                continue
            name, retain, axis = spec
            try:
                matches = [e for e in storey.elements[:i] if e.name == name]
                if len(matches) != 1:
                    raise ValueError("missing or ambiguous earlier target")
                targets, cutters = _bodies(matches[0]), _bodies(member)
                path = _path(targets, axis)
                plane = _plane(path if retain == "start" else path[::-1], cutters)
                planned.append((targets, cutters, plane))
            except ValueError as exc:
                raise DisplacementError(f'carve="cut" {name!r} by {member.name!r}: {exc}') from exc
    return planned
