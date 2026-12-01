"""Parse base pairs from a projected Rfam structure annotation."""

import string


def pairs(db: str, planar: bool = False) -> set[tuple[int, int]]:
    stacks = {x: [] for x in '([{<' + string.ascii_uppercase}
    closes = dict(zip(')]}>' + string.ascii_lowercase, '([{<' + string.ascii_uppercase))
    result = set()
    for i, x in enumerate(db):
        if x in stacks:
            stacks[x].append(i)
        elif x in closes:
            opening = closes[x]
            if not stacks[opening]:
                raise ValueError('Unbalanced annotation')
            j = stacks[opening].pop()
            if not planar or opening == '(':
                result.add((j, i))
        elif x != '.':
            raise ValueError(f'Unknown structure character: {x}')
    if any(stacks.values()):
        raise ValueError('Unbalanced annotation')
    return result
