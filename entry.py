"""Peak Loop, a deterministic railway sketch by Penny Circuit."""

import json
import sys

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import cdist


def backbone(points, risk, stretch):
    length = cdist(points, points)
    tree = minimum_spanning_tree(length).toarray()
    graph = nx.from_numpy_array(tree + tree.T)
    routes = shortest_path(tree, directed=False)
    pairs = np.triu_indices(len(points), 1)
    scale = 1 / (length + np.eye(len(points)))
    while True:
        bridges = list(nx.bridges(graph))
        exposed = sum(length[i, j] for i, j in bridges)
        direct = np.mean((routes * scale)[pairs])
        if exposed <= risk * graph.size(weight="weight") and direct < stretch:
            break

        # A chord protects exactly the bridges separating its two endpoints.
        saved = np.zeros_like(length)
        for i, j in bridges:
            side = routes[i] < routes[j]
            saved += length[i, j] * (side[:, None] != side)
        best = -1
        for i, j in zip(*pairs):
            cost = length[i, j]
            if (cost > 19 and saved[i, j] == 0) or graph.has_edge(i, j):
                continue
            via = routes[:, i, None] + cost + routes[j]
            updated = np.minimum(routes, np.minimum(via, via.T))
            gain = np.sum((routes - updated) * scale) / len(points)
            value = (gain + saved[i, j] * (0.018 if direct > stretch else 3)) / cost
            if value > best:
                best, choice = value, (int(i), int(j), updated)
        if best <= 0:
            break
        i, j, routes = choice
        graph.add_edge(i, j, weight=length[i, j])
    # Reconsider early choices once the later shortcuts are in place.
    for cost, i, j in sorted(
        ((length[i, j], i, j) for i, j in graph.edges()), reverse=True
    ):
        graph.remove_edge(i, j)
        if nx.is_connected(graph):
            vulnerable = sum(length[u, v] for u, v in nx.bridges(graph))
            if vulnerable <= risk * graph.size(weight="weight"):
                paths = shortest_path(nx.to_numpy_array(graph), directed=False)
                if np.mean((paths * scale)[pairs]) <= stretch + 0.018:
                    continue
        graph.add_edge(i, j, weight=cost)
    return list(graph.edges())


def serve(points, edges, people, target):
    cells = people[:, :2]
    weight = people[:, 2] / people[:, 2].sum()
    nodes = points.tolist()
    links = []

    def coverage(a, b):
        delta = b - a
        t = np.clip((cells - a) @ delta / (delta @ delta), 0, 1)
        return np.sum((cells - a - t[:, None] * delta) ** 2, axis=1) < 0.999

    counts = np.zeros(len(cells), dtype=int)
    for i, j in edges:
        counts += coverage(points[i], points[j])

    # Offer each straight segment a small detour, charging only for extra track.
    for i, j in edges:
        a, b = points[i], points[j]
        length = np.linalg.norm(a - b)
        counts -= coverage(a, b)
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / length
        best = weight @ ((counts == 0) & coverage(a, b))
        bend = None
        for t in (0.25, 0.5, 0.75):
            for shift in np.arange(-1.6, 1.61, 0.2):
                c = np.clip(a + t * (b - a) + shift * normal, -30, 30)
                extra = np.linalg.norm(a - c) + np.linalg.norm(b - c) - length
                if extra < 1e-6 or extra > length * 0.105:
                    continue
                gain = weight @ ((counts == 0) & (coverage(a, c) | coverage(c, b)))
                if gain - 0.002 * extra > best:
                    best, bend = gain - 0.002 * extra, c
        if bend is None:
            counts += coverage(a, b)
            links.append((i, j))
        else:
            counts += coverage(a, bend).astype(int) + coverage(bend, b)
            links.extend([(i, len(nodes)), (len(nodes), j)])
            nodes.append(bend.tolist())

    # Attach short branches where the next kilometre serves the most people.
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix

    offsets = np.array([[0, 0], [0.45, 0.45], [0.45, -0.45], [0, 0.45], [0.45, 0]])
    tips = np.clip((cells[:, None] + offsets).reshape(-1, 2), -30, 30)
    nearby = cKDTree(tips).sparse_distance_matrix(
        cKDTree(cells), 0.999, output_type="coo_matrix"
    )
    nearby.data[:] = 1
    reach = csr_matrix(nearby)
    dist = np.full(len(tips), np.inf)
    anchor = np.zeros(len(tips), int)
    foot = np.zeros_like(tips)

    def update(index):
        i, j = links[index]
        a, b = np.array(nodes[i]), np.array(nodes[j])
        delta = b - a
        t = np.clip((tips - a) @ delta / (delta @ delta), 0, 1)
        projection = a + t[:, None] * delta
        d = np.linalg.norm(tips - projection, axis=1)
        mask = d < dist
        dist[mask], anchor[mask], foot[mask] = d[mask], index, projection[mask]

    for index in range(len(links)):
        update(index)
    for _ in range(500):
        remaining = weight * (counts == 0)
        if remaining.sum() < 1 - target:
            break
        rank = (reach @ remaining) / (dist + 0.18)
        rank[dist < 0.08] = 0
        best = 0
        take = min(48, len(rank))
        for k in np.argpartition(rank, -take)[-take:]:
            a, b = foot[k], tips[k]
            if dist[k] < 0.08:
                continue
            gain = remaining @ coverage(a, b) / (dist[k] + 0.1)
            if gain > best:
                best, choice = gain, k
        if best == 0:
            break
        a, b = foot[choice].copy(), tips[choice]
        index = anchor[choice]
        i, j = links[index]
        start = i if np.linalg.norm(nodes[i] - a) < 1e-6 else j
        if np.linalg.norm(nodes[start] - a) > 1e-6:
            start = len(nodes)
            nodes.append(a.tolist())
            links[index] = (i, start)
            links.append((start, j))
            # Reassign projections on the second half of the split edge.
            dist[anchor == index] = np.inf
            update(index)
            update(len(links) - 1)
        links.append((start, len(nodes)))
        nodes.append(b.tolist())
        counts += coverage(a, b)
        update(len(links) - 1)
    return dict(nodes=nodes, links=links, peaks=list(range(len(points))))


def design(city):
    points = np.array(city["peaks"], float)
    people = np.array(city["people"], float)
    mass = people[:, 2].sum()
    concentration = np.sort(people[:, 2])[-400:].sum() / mass
    risk = np.clip(0.39 * concentration - 0.091, 0.024, 0.12)
    compact = np.clip((4e6 - mass) / 1.5e6, 0, 1)
    edges = backbone(points, risk + 0.145 * compact, 1.334 + 0.108 * compact)
    target = np.clip(
        0.525 + 0.24 * np.log(mass / 2.5e6) + 1.36 * max(0, concentration - 0.48),
        0.53,
        0.744,
    )
    return serve(points, edges, people, target)


if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        network = design(json.load(source))
    with open(sys.argv[2], "w") as destination:
        json.dump(network, destination)
