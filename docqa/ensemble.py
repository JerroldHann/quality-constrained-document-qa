"""Seed order 1701, 1702, 1703. Input values are normalized signatures."""


def early_exit(first, second, third):
    if first == second:
        return 0, 2
    return (1 if second == third() else 0), 3
