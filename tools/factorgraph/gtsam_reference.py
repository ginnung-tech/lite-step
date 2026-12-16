"""The same solve as ``graph.solve``, through GTSAM: the reference the tests hold ``lm.py`` to
(``lite_step/tests/test_tools_factorgraph.py`` ``AgainstGtsam``), and the way in for specialised workflows that
want GTSAM itself (its other factors, iSAM2). The main flow never uses it: ``graph.solve`` is ``lm.py`` on every
platform. Install with ``pip install -e ".[gtsam]"`` (Linux and macOS: GTSAM has no Windows wheel).

GTSAM's own factors for what it has (the reprojection, the point and pose priors) and its optimizer and marginals;
the factors it lacks (length, the scalar priors, sun_shadow) wrap ``graph.factor_fn``.
"""

from __future__ import annotations

import numpy as np

from tools.factorgraph import graph as G


def _custom(gtsam, noise, keys, kinds, fn):
    def error(this, values, jacobians):
        vals = []
        for k, kind in zip(this.keys(), kinds):
            if kind == "pose":
                P = values.atPose3(k)
                vals.append((np.asarray(P.rotation().matrix()), np.asarray(P.translation())))
            elif kind == "point":
                vals.append(np.asarray(values.atPoint3(k)))
            else:
                vals.append(np.asarray(values.atVector(k)))
        r, Js = fn(vals, jacobians is not None)
        if jacobians is not None:
            for i, J in enumerate(Js):
                jacobians[i] = np.asarray(J, dtype=np.float64)
        return np.atleast_1d(np.asarray(r, dtype=np.float64))
    return gtsam.CustomFactor(noise, list(keys), error)


def _build(graph: G.Graph):
    import gtsam

    keys, kinds, initial = {}, {}, gtsam.Values()
    for i, (nid, node) in enumerate(graph.nodes.items()):
        v = G.node_value(node)
        if node.type == "camera_pose":
            k = gtsam.symbol("x", i)
            initial.insert(k, gtsam.Pose3(gtsam.Rot3(v[0]), v[1]))
            kinds[nid] = "pose"
        elif node.type in G.SCALAR_NODES:
            k = gtsam.symbol("s", i)
            initial.insert(k, v)
            kinds[nid] = "vector"
        else:
            k = gtsam.symbol("p", i)
            initial.insert(k, v)
            kinds[nid] = "point"
        keys[nid] = k
    fg = gtsam.NonlinearFactorGraph()
    for f in graph.factors:
        if not f.enabled:
            continue
        noise = gtsam.noiseModel.Isotropic.Sigma(G._dim(f), f.sigma)
        if f.kernel == "huber":
            noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(G.HUBER_K), noise)
        if f.type == "reprojection":
            K = f.K
            cal = gtsam.Cal3_S2(K[0][0], K[1][1], 0.0, K[0][2], K[1][2])
            g = gtsam.GenericProjectionFactorCal3_S2(np.asarray(f.measurement, dtype=np.float64), noise,
                                                     keys[f.nodes[0]], keys[f.nodes[1]], cal)
        elif f.type == "control_prior":
            g = gtsam.PriorFactorPoint3(keys[f.nodes[0]], np.asarray(f.measurement, dtype=np.float64), noise)
        elif f.type == "gauge_prior":
            m = f.measurement
            g = gtsam.PriorFactorPose3(keys[f.nodes[0]], gtsam.Pose3(gtsam.Rot3(np.asarray(m["R"], dtype=float)),
                                                                     np.asarray(m["c"], dtype=float)), noise)
        else:
            g = _custom(gtsam, noise, [keys[n] for n in f.nodes], [kinds[n] for n in f.nodes], G.factor_fn(f))
        fg.add(g)
    return fg, initial, keys


def _build_factor(gtsam, f, keys, kinds):
    noise = gtsam.noiseModel.Isotropic.Sigma(G._dim(f), f.sigma)
    if f.kernel == "huber":
        noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(G.HUBER_K), noise)
    if f.type == "reprojection":
        K = f.K
        cal = gtsam.Cal3_S2(K[0][0], K[1][1], 0.0, K[0][2], K[1][2])
        return gtsam.GenericProjectionFactorCal3_S2(np.asarray(f.measurement, dtype=np.float64), noise,
                                                    keys[f.nodes[0]], keys[f.nodes[1]], cal)
    if f.type == "control_prior":
        return gtsam.PriorFactorPoint3(keys[f.nodes[0]], np.asarray(f.measurement, dtype=np.float64), noise)
    if f.type == "gauge_prior":
        m = f.measurement
        return gtsam.PriorFactorPose3(keys[f.nodes[0]], gtsam.Pose3(gtsam.Rot3(np.asarray(m["R"], dtype=float)),
                                                                    np.asarray(m["c"], dtype=float)), noise)
    return _custom(gtsam, noise, [keys[n] for n in f.nodes], [kinds[n] for n in f.nodes], G.factor_fn(f))


def solve_incremental(graph: G.Graph, steps: list[list[str]], *, relinearize_skip: int = 1,
                      extra_updates: int = 3, settle: int = 50, settle_tol: float = 1e-12) -> tuple[dict, list[float]]:
    """iSAM2 against the batch solve (spec "iSAM2 against batch"): the graph's nodes arrive in ``steps`` (each a list
    of node ids, a camera with the points it first sees, as a person's photos arrive one by one), and each step adds
    the factors whose nodes have all arrived. Returns the final values (``{node id: (R, c)}`` or a point) and the
    graph's error after each step. Every node must be in exactly one step. After the last step iSAM2 is updated until
    its error changes by less than ``settle_tol`` (relative), at most ``settle`` times: one update is one Gauss-Newton
    step on what it relinearised, so the end of a run needs a few to reach the optimum a batch solve reaches."""
    import gtsam

    named = [n for step in steps for n in step]
    if sorted(named) != sorted(graph.nodes) or len(set(named)) != len(named):
        raise ValueError("every node of the graph must arrive in exactly one step")
    _, initial_all, keys = _build(graph)
    kinds = {nid: ("pose" if node.type == "camera_pose" else "vector" if node.type in G.SCALAR_NODES else "point")
             for nid, node in graph.nodes.items()}
    params = gtsam.ISAM2Params()
    params.setRelinearizeThreshold(0.0)
    params.relinearizeSkip = relinearize_skip
    isam = gtsam.ISAM2(params)
    arrived: set[str] = set()
    added: set[str] = set()
    errors = []
    for step in steps:
        new_values = gtsam.Values()
        for nid in step:
            k = keys[nid]
            if kinds[nid] == "pose":
                new_values.insert(k, initial_all.atPose3(k))
            elif kinds[nid] == "vector":
                new_values.insert(k, initial_all.atVector(k))
            else:
                new_values.insert(k, initial_all.atPoint3(k))
        arrived |= set(step)
        fg = gtsam.NonlinearFactorGraph()
        for f in graph.factors:
            if f.enabled and f.id not in added and all(n in arrived for n in f.nodes):
                fg.add(_build_factor(gtsam, f, keys, kinds))
                added.add(f.id)
        isam.update(fg, new_values)
        for _ in range(extra_updates):
            isam.update()
        errors.append(float(isam.getFactorsUnsafe().error(isam.calculateEstimate())))
    for _ in range(settle):
        before = errors[-1]
        isam.update()
        errors[-1] = float(isam.getFactorsUnsafe().error(isam.calculateEstimate()))
        if abs(before - errors[-1]) <= settle_tol * max(1.0, before):
            break
    result = isam.calculateEstimate()
    values = {}
    for nid in graph.nodes:
        if kinds[nid] == "pose":
            P = result.atPose3(keys[nid])
            values[nid] = (np.asarray(P.rotation().matrix()), np.asarray(P.translation()))
        elif kinds[nid] == "vector":
            values[nid] = np.asarray(result.atVector(keys[nid]))
        else:
            values[nid] = np.asarray(result.atPoint3(keys[nid]))
    return values, errors


def solve(graph: G.Graph, *, max_iterations: int = 100) -> G.Solution:
    import gtsam

    fg, initial, keys = _build(graph)
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(max_iterations)
    params.setRelativeErrorTol(1e-10)
    params.setAbsoluteErrorTol(1e-12)
    opt = gtsam.LevenbergMarquardtOptimizer(fg, initial, params)
    result = opt.optimize()
    iterations = int(opt.iterations())
    settings = {"solver": f"gtsam {getattr(gtsam, '__version__', '?')} LevenbergMarquardt"}
    values = {}
    for nid, node in graph.nodes.items():
        if node.type == "camera_pose":
            P = result.atPose3(keys[nid])
            values[nid] = (np.asarray(P.rotation().matrix()), np.asarray(P.translation()))
        elif node.type in G.SCALAR_NODES:
            values[nid] = np.asarray(result.atVector(keys[nid]))
        else:
            values[nid] = np.asarray(result.atPoint3(keys[nid]))
    C, offs = None, {}
    try:
        marg = gtsam.Marginals(fg, result)
        kv = gtsam.KeyVector()
        o = 0
        for nid, node in graph.nodes.items():
            kv.append(keys[nid])
            d = G.DOF[node.type] if node.type != "camera_pose" else 6
            offs[nid] = (o, o + d)
            o += d
        C = np.asarray(marg.jointMarginalCovariance(kv).fullMatrix())
        settings["gaugeFixed"] = True
    except RuntimeError as e:
        settings["gaugeFixed"] = False
        settings["covarianceWhyNot"] = str(e)
    estimates, covariance, pids, point_joint = G.estimates_and_covariance(graph, values, C, offs)
    ev, version = G._version(graph, settings)
    return G.Solution(version=version, evidence_hash=ev, settings=settings, estimates=estimates,
                      covariance=covariance, residuals=G.residual_rows(graph, values),
                      cost=float(fg.error(result)), iterations=iterations,
                      converged=iterations < max_iterations and float(opt.lambda_()) < params.getlambdaUpperBound(),
                      message=f"error {float(fg.error(initial)):.6g} -> {float(fg.error(result)):.6g}",
                      point_ids=pids if point_joint is not None else [], point_joint=point_joint)
