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
