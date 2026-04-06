from collections import deque

# Graph of delivery locations
graph = {
    'Warehouse': ['Area1', 'Area2'],
    'Area1': ['Area3', 'Area4'],
    'Area2': ['Area5'],
    'Area3': [],
    'Area4': [],
    'Area5': []
}

def dfs(graph, start):
    visited = []
    
    def dfs_util(node):
        if node not in visited:
            visited.append(node)
            for neighbor in graph[node]:
                dfs_util(neighbor)
    
    dfs_util(start)
    return visited

def bfs(graph, start):
    visited = []
    queue = deque([start])
    
    while queue:
        node = queue.popleft()
        if node not in visited:
            visited.append(node)
            queue.extend(graph[node])
    
    return visited

print("DFS Route:", dfs(graph, 'Warehouse'))
print("BFS Route:", bfs(graph, 'Warehouse'))