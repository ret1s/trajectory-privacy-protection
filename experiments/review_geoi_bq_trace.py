"""Reconstruct Table 3.1 from archived coordinates and public resources. Never draw new noise."""
import csv
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import laplace
from scipy.sparse.csgraph import dijkstra
from evaluation.lane_travel import matrix

from benchmark.anchor_belief import AnchorBelief, PublicAnchorModel
from benchmark.cache_exploration import mask_bits
from benchmark.defined_service_scores import DefinedPublicPurposeTable
from benchmark.exact_public_reference import ExactReferencePortfolio, certified_goals
from benchmark.finite_query_kernel import FiniteCenteredKernel, quantize_scores
from benchmark.targeted_cache_exploration import TargetedCachePolicy, TargetedExploreLibrary
from benchmark.session_poi_cache import SessionCoverClient
from experiments.main_depth_study_20261014 import Utility, public, read, sha, DATA
from data.lane_states import catalogue_summary

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/defense/2026-12/architecture_review"
WORK = ROOT / "build/pipeline"
BENCH = ROOT / "artifacts/benchmarks"
DEPTH = BENCH / "main_depth_20261014_v1"
PAPER = BENCH / "paper_comparison_20261028_v1"
ARM = "cache_target_g1"


def inputs():
    protocol = read(DEPTH / "protocol.json")
    for path, digest in {**protocol["source_sha256"], **protocol["public_inputs_sha256"]}.items():
        assert sha(ROOT / path) == digest, path
    assert sha(DATA) == protocol["pinned_reused_dataset_sha256"]
    path = "families/cache-029.json.gz"
    trip, other = [read(directory / path)["trips"][0] for directory in (DEPTH, PAPER)]
    assert trip["native_session_id"] == other["native_session_id"] == "cache-029_day7"
    assert trip["draw"] == other["draw"] == 1 and trip["truth"] == other["truth"]
    assert trip["events"][ARM] == other["events"]["geoi_bq"]
    gps = {int(pt["time_s"]): (pt["lat"], pt["lon"])
           for pt in read(DATA)["traces"][trip["native_session_id"]]}
    digests = {d.name: sha(d / path) for d in (DEPTH, PAPER)}
    for directory in (DEPTH, PAPER):
        assert digests[directory.name] == read(directory/"generation.json")["family_files_sha256"]["cache-029.json.gz"]
    return trip, other, gps, digests


def resources():
    spec = read(DEPTH / "resources.json")
    rn, ref, reply, ids = public.resources(WORK)
    _, inv, count = np.unique(np.floor(rn.xy / 120.).astype(np.int64), axis=0,
                              return_inverse=True, return_counts=True)
    prior = 1. / count[inv]
    prior /= prior.sum()
    model = PublicAnchorModel(rn, ref, prior, spacing_m=200., cache_path=WORK / "belief01.npz")
    for name, value in (("catalogue", rn.catalogue_sha256), ("reference", ref.sha256),
                        ("reply", reply.sha256), ("belief", model.sha256)):
        assert spec[name + "_sha256"] == value, name
    assert ids.tolist() == spec["latent_states"]
    table = DefinedPublicPurposeTable(ref, reply, ids, destinations=spec["public_destinations"])
    pools = ExactReferencePortfolio(reply, ref, table)
    goals = certified_goals(pools, width=24)
    assert [list(g) for g in goals] == spec["public_portfolio_goals"]
    library = TargetedExploreLibrary(rn, goals, pools, travel_scale_s=60)
    policy = TargetedCachePolicy(library, table, pools, use_simulator=True)
    print("Map / representatives / POIs / goals", len(rn), len(model.xy), len(reply.pois), len(goals))
    return rn, model, policy, Utility(ref, reply), len(count)


def choices(policy, prev, known, b, cert, taken):
    if prev is None:
        actions, g, _ = policy.initial.public_tables(None, 3)
        mass = [1] * len(actions)
        gains = [policy.portfolio.pool(a.frames[0]).bit_count() for a in actions]
        potential = {}
    else:
        actions, g, gains, mass = policy.public_tables(prev, known, 3)
        assert list(mass) == cert["public_base_masses"]
        assert list(gains) == cert["public_novel_POI_counts"]
        potential = dict(policy.library.targeted(prev, known, 3))
    raw = np.einsum("i,ij->j", b, g, optimize=False)
    assert len(actions) == cert["public_library_size"]
    np.testing.assert_allclose(raw, cert["planning_scores_binary64"], atol=2e-14, rtol=0)
    f = quantize_scores(raw)
    assert list(f) == cert["integer_scores"]
    eps = Fraction.from_float(cert["epsilon_Q_upper"])
    kernel = FiniteCenteredKernel(mass, eps)
    assert str(kernel.alpha) == cert["alpha"] and str(kernel.public_total) == cert["public_draw_total"]
    assert eps <= Fraction(1, cert["block"] * (cert["block"] + 1))
    weights = kernel.integer_weights(f)
    low = 0
    rows = []
    for i, (a, weight) in enumerate(zip(actions, weights)):
        chosen = a.frames == taken
        if chosen:
            # Consistency only. Both ends must select this segment, neither is a recovered draw.
            for edge in (low, low + weight - 1):
                assert kernel.sample(f, randbelow=lambda n: edge) == i
        rows.append(dict(index=i, selected=chosen, frames=a.frames, new=gains[i],
                         potential=potential.get(a, 0), m=mass[i], w=mass[i]/sum(mass),
                         v=raw[i], f=f[i], z=f[i]/65536, p=weight/kernel.public_total,
                         first_integer=low, stop_exclusive=low+weight, g=g[:, i]))
        low += weight
    assert low == kernel.public_total and sum(r["selected"] for r in rows) == 1
    assert abs(sum(r["z"] * r["w"] for r in rows) - cert["public_base_score"]) < 1e-14
    return dict(actions=rows, epsilon=float(eps), alpha=str(kernel.alpha),
                mu=cert["public_base_score"], total=low, draw=None)


def check_routes(history, rn):
    # Check the time constraint on the actual directed graph, not a straight line.
    arcs = set()
    for i, step in enumerate(history):
        if "plan" not in step:
            continue
        for action in step["plan"]["actions"]:
            last = history[i-1]["q_ids"] if i else None
            for frame in action["frames"]:
                if last is not None:
                    arcs.update(zip(last, frame))
                last = frame
    travel = matrix(rn, time=True)
    for start in sorted({u for u, _ in arcs}):
        dist = dijkstra(travel, indices=start, limit=20.0000001, directed=True)
        for u, end in arcs:
            if u == start:
                assert dist[end] <= 20.0000001, (u, end)
    print("Verified unique directed transitions", len(arcs))


def replay():
    trip, paper, gps, digests = inputs()
    rn, model, policy, util, small = resources()
    reply = util.reply
    filt = AnchorBelief(model)
    ids = np.array(policy.table.states)
    projection = cKDTree(rn.xy[ids]).query(model.xy)[1]
    client = SessionCoverClient(reply.categories, len(reply.pois), k=5, response_l=60,
                                session_token=trip["session_id"], static_catalogue_id=reply.sha256)
    history = []
    q = trip["sampled_states"][ARM]
    destination = trip["truth"][-1]["state"]

    def server(req):
        state = rn.nearest(*req["coordinate"])[0]
        return [row[row >= 0].tolist() for row in reply.query_indices(state)]

    for i in range(10):
        t = 20*i
        truth, z, ledger = trip["truth"][i], trip["GeoI_anchors"][i], trip["GeoI_ledger"][i]
        x = np.array(rn.point_xy(*gps[t]))
        assert np.array_equal(x, truth["xy"]) and rn.nearest(*gps[t])[0] == truth["state"]
        assert ledger["private_read"] == (i % 3 == 0)
        before = filt.weights.copy()
        predicted = model.predict(before, 20) if i else before.copy()
        like = model.emission(z, filt.previous) if ledger["private_read"] else None
        post = filt.update(z, t, observed=ledger["private_read"])
        if like is not None:
            np.testing.assert_allclose(post, predicted*like/(predicted @ like), atol=1e-14)
        else:
            assert np.array_equal(predicted, post)
        b = np.bincount(projection, weights=post, minlength=len(ids))
        b /= b.sum()
        step = dict(t=t, gps=gps[t], state=truth["state"], xy=x, anchor=z, ledger=ledger,
                    before=before, predicted=predicted, likelihood=like, posterior=post, projected=b)
        if i % 3 == 0:
            if i:
                dist = np.linalg.norm(x-rn.point_xy(*trip["GeoI_anchors"][i-1]))
                step.update(distance_old=dist, probability_reuse=laplace.cdf(200-dist, scale=100),
                            noise=None, noisy_distance=None)
            if ledger["branch"] == "fresh":
                dist = np.linalg.norm(x-rn.xy, axis=1)
                prob = np.exp(-dist/200)
                matches = np.flatnonzero((rn.lats == z[0]) & (rn.lons == z[1]))
                step["rem"] = dict(matching_ids=matches, distance=dist[matches[0]], total=prob.sum(),
                                   weight=prob[matches[0]], ideal_p=prob[matches].sum()/prob.sum(),
                                   gumbels=None)
            cert = trip["Q_certificates"][ARM][i]
            step["plan"] = choices(policy, tuple(q[i-1]) if i else None, mask_bits(client.session_known),
                                    b, cert, tuple(map(tuple, q[i:i+3])))
        coords = [list(rn.latlon(s)) for s in q[i]]
        assert coords == trip["events"][ARM][i]["coordinates"]
        wire = client.step(t, coords, server)
        for c in ("current", "known", "session"):
            assert np.packbits(wire[c]).tobytes().hex() == paper["masks"]["geoi_bq"][i][c]
            assert np.flatnonzero(wire[c]).tolist() == trip["retrieved_POI_indices"][ARM][i][c]
            assert util.score(truth["state"], destination, wire[c]) == trip["utility"][ARM][i][c] == paper["utility"]["geoi_bq"][i][c]
        answers = {}
        for purpose, rows in util.refs(truth["state"], destination).items():
            answers[purpose] = {}
            for cat, (all_ids, target) in zip(util.ranking.categories, rows):
                local = [v for v in all_ids if wire["session"][v]]
                answers[purpose][cat] = dict(target=target, local=local,
                    recall=len(set(target) & set(local[:5]))/len(target) if target else None)
        step.update(q_ids=q[i], q=coords, received=wire["replies"], cache=np.flatnonzero(wire["session"]),
                    current=np.flatnonzero(wire["current"]), answers=answers,
                    utility=trip["utility"][ARM][i]["session"])
        history.append(step)
        if t == 100:
            client = SessionCoverClient.restore(client.checkpoint(), session_token=trip["session_id"],
                                                static_catalogue_id=reply.sha256)
    check_routes(history, rn)
    data = dict(family_sha256=digests, session=trip["native_session_id"], draw=1,
                map=catalogue_summary(rn), unique_xy=len(model.coordinate_index), cells120=small,
                cells200=len(model.xy), state_ids=model.state_ids, cell_xy=model.xy, prior=model.prior,
                planning_ids=ids, projection=projection, destinations=policy.table.destinations,
                local_destination=destination, categories=reply.categories, pois=reply.pois, steps=history)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist())
    (OUT / "trace.json.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))
    with (OUT / "actions.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        fields = "index selected new potential m w v f z p first_integer stop_exclusive".split()
        writer.writerow(["t", *fields, "total", "frames"])
        for step in history[::3]:
            for a in step["plan"]["actions"]:
                writer.writerow([step["t"], *[a[k] for k in fields], step["plan"]["total"], a["frames"]])
    with (OUT / "timeline.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["t", "gps_lat", "gps_lon", "gps_state", "branch", "spent_before", "spent_after",
                         "anchor_lat", "anchor_lon", "distance_to_old_m", "probability_reuse", "noise",
                         "peak_cell", "prior_at_peak", "before_at_peak", "predicted_at_peak",
                         "likelihood_at_peak", "posterior_at_peak", "plan_t", "segment_index", "frame",
                         *[f"q{i+1}_{key}" for i in range(5) for key in ("state", "lat", "lon")],
                         "returned_count", "unique_current", "unique_session", "nearest", "fastest",
                         "radius", "detour", "restaurant_reference", "restaurant_result", "restaurant_recall"])
        for i, step in enumerate(history):
            log = step["ledger"]
            k = int(np.argmax(step["posterior"]))
            plan = history[i - i % 3]
            selected = next(r for r in plan["plan"]["actions"] if r["selected"])
            rest = step["answers"]["nearest_distance"]["restaurant"]
            writer.writerow([step["t"], *step["gps"], step["state"], log["branch"],
                             log["spent_units"] - log["cost_units"], log["spent_units"], *step["anchor"],
                             step.get("distance_old"), step.get("probability_reuse"),
                             "not_retained" if "distance_old" in step else "not_used", k, model.prior[k],
                             *[step[key][k] if step[key] is not None else None
                               for key in ("before", "predicted", "likelihood", "posterior")],
                             plan["t"], selected["index"], 1+i%3,
                             *[v for state, point in zip(step["q_ids"], step["q"]) for v in (state, *point)],
                             sum(len(row) for reply_rows in step["received"] for row in reply_rows),
                             len(step["current"]), len(step["cache"]),
                             *[step["utility"][key]["recall5"] for key in
                               ("nearest_distance", "fastest_travel", "within_radius", "minimum_detour")],
                             rest["target"], rest["local"][:5], rest["recall"]])
    np.savez_compressed(WORK/"map.npz", xy=rn.xy, edges=np.array(list(rn.graph.edges())),
                        transition_row=model.transition(20).getrow(int(np.argmax(history[2]["posterior"]))).toarray()[0],
                        access=reply.access, poi_xy=rn.xy[[p["vertex"] for p in reply.pois]],
                        s0=rn.lane_indices[rn.graph.nodes[history[0]["state"]]["lane_id"]])
    print("Checked 10 observations, 4 segment distributions, all service masks and metrics.")


if __name__ == "__main__":
    replay()
