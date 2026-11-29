from warehouse_swarm.planning.astar import astar


def test_astar_finds_reachable_path_around_wall():
    path = astar((0, 0), (4, 0), 5, 5, {(1, 0), (2, 0), (3, 0)})
    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (4, 0)
    assert not set(path) & {(1, 0), (2, 0), (3, 0)}


def test_astar_returns_none_when_goal_unreachable():
    blocked = {(x, 1) for x in range(3)}
    assert astar((1, 0), (1, 2), 3, 3, blocked) is None
