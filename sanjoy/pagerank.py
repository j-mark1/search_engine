DAMPING = 0.85
ITERATIONS = 20

# (1 - d) + d * sum(PR(T) / C(T)) over the pages T that link to A.
# out_links[page] is the set of pages it links to
def pagerank(out_links, iterations=ITERATIONS):
    ranks = [1.0] * len(out_links)
    for _ in range(iterations):
        new_ranks = [1 - DAMPING] * len(out_links)
        for page, targets in enumerate(out_links):
            for target in targets:
                new_ranks[target] += DAMPING * ranks[page] / len(targets)
        ranks = new_ranks
    return ranks