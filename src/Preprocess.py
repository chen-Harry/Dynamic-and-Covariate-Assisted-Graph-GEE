import numpy as np
from collections import defaultdict

def transform_to_GEE_format(E, n, vertex_label_transform, **kwargs):
    """
    Given a DataFrame E with columns 'v_i', 'v_j', 'Label', and 'Weight',
    return:
    X: s by 3 edge list
    Y: n by 1 labels vector
    n: number of nodes
    """
    X = E[['v_i', 'v_j', 'Weight']].values
    Y = vertex_label_transform(E[['v_i', 'v_j', 'Label']].values, n, **kwargs)
    return X, Y

def threshold_vertex_labels(E, n, thresholds):
    """
    Given a matrix E with where each row is of the form [v_i, v_j, Label],
    where v_i and v_j are vertex IDs, Label is a label (0 or 1),
    and a list of thresholds,
    return a vector of labels according to which threshold is met
    e.g. thresholds = [0, 1, 3] means:
    - label 0 if degree <= 0
    - label 1 if degree > 0 and <= 1
    - label 2 if degree > 1 and <= 3
    """
    E = np.array(E)
    # only edges with Label == 1 are considered
    E = E[E[:, 2] == 1]
    degree_count = defaultdict(int)
    for u, v, _ in E:
        degree_count[u] += 1
        degree_count[v] += 1

    Y = np.zeros(n, dtype=int)
    
    for v in range(n):
        count = degree_count[v]
        # Vertex {v} has degree count: {count}
        label = 0
        for i, threshold in enumerate(thresholds):
            # Checking threshold {threshold} for vertex {v} with count {count}
            if count >= threshold:
                # labels are 0-indexed
                label = i
            else:
                break
        Y[v] = label

    return np.array(Y).reshape(-1, 1)