"""Example local planner for tools/rapid order. Return original node indices."""


def order(nodes):
    # Prefer the latest ready operation, keeping its parents ahead of it.
    import heapq
    todo = [len(node["after"]) for node in nodes]
    children = [[] for _ in nodes]
    ready = []
    for i, node in enumerate(nodes):
        for parent in node["after"]:
            children[parent].append(i)
        if not todo[i]:
            heapq.heappush(ready, -i)
    result = []
    while ready:
        i = -heapq.heappop(ready)
        result.append(i)
        for child in children[i]:
            todo[child] -= 1
            if not todo[child]:
                heapq.heappush(ready, -child)
    return result
