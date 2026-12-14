"""Lexicographically first exact cover for each matrix in one batch."""
import os

INDEX = [str(i) for i in range(64)]
BITS = [1 << i for i in range(64)]
LANES = [1 << (65 * j) for j in range(30)]
UNITS = [sum(LANES[:n]) for n in range(31)]
GUARDS = UNITS[30] << 64
FULL = (1 << 64) - 1


def prepare(i, ctx):
    table, rows, lines, failed, columns, keep, pending = ctx
    mask = conflict = 0
    for j in lines[i]:
        mask |= LANES[j]
        conflict |= columns[j]
    keep[i] = FULL ^ conflict
    rows[i] = mask
    return mask


def witness(left, available, ctx, budget=-1):
    table, rows, lines, failed, columns, keep, pending = ctx
    selected = 0
    while left:
        # One guard bit per lane. Only the first borrow matters.
        active = table & (available * left)
        rest = active - left
        if rest & GUARDS:
            return -1
        # Strip one candidate per column. Subtracting from a lane's
        # guard leaves its guard set exactly when the lane is now empty.
        work = active & rest
        bad = ((GUARDS - work) >> 64) & left
        if bad:
            while bad:
                bit = columns[bad.bit_length() // 65] & available
                if not bit:
                    return -1
                selected |= bit
                i = bit.bit_length() - 1
                left ^= rows[i] or prepare(i, ctx)
                available &= keep[i]
                bad &= left
            continue

        # A short include-first search fixes a prefix in priority order.
        # Failed inclusions consume more of the budget than successes.
        if budget > 0:
            i = available.bit_length() - 1
            mask = rows[i] or prepare(i, ctx)
            tail = witness(left ^ mask, available & keep[i], ctx, budget - 1)
            if tail >= 0:
                return selected | tail | BITS[i]
            available ^= BITS[i]
            budget = budget - 3 if budget > 3 else 0
            continue

        # All remaining columns have candidates, so available determines left.
        if available in failed:
            return -1
        while not bad:
            work &= work - left
            bad = ((GUARDS - work) >> 64) & left
        choices = columns[bad.bit_length() // 65] & available
        while choices:
            i = choices.bit_length() - 1
            mask = rows[i] or prepare(i, ctx)
            tail = witness(left ^ mask, available & keep[i], ctx)
            if tail >= 0:
                # Only the successful transition out of prefix search
                # records a residual problem. Pure feasibility calls use -1.
                if budget == 0:
                    pending[:] = left, available
                return selected | tail | BITS[i]
            choices ^= BITS[i]
        failed.add(available)
        return -1
    return selected


def cover(lines, n, count):
    # Assign higher bits to earlier rows, so bit_length gives priority.
    lines.reverse()
    columns = [0] * count
    for bit, row in zip(BITS, lines):
        for j in row:
            columns[j] |= bit
    table = 0
    for m in columns[::-1]:
        table = (table << 65) | m
    rows = [0] * n
    keep = [0] * n
    pending = []
    ctx = table, rows, lines, set(), columns, keep, pending
    solution = witness(UNITS[count], (1 << n) - 1, ctx, 7)
    if solution < 0:
        return '-1'
    if pending:
        left, available = pending
        while left:
            i = available.bit_length() - 1
            bit = BITS[i]
            mask = rows[i] or prepare(i, ctx)
            if not solution & bit:
                tail = witness(left ^ mask, available & keep[i], ctx)
                if tail < 0:
                    available ^= bit
                    continue
                # Keep fixed and forced rows, replacing just the suffix.
                solution = (solution & ~available) | bit | tail
            left ^= mask
            available &= keep[i]
    answer = []
    while solution:
        i = solution.bit_length() - 1
        answer.append(INDEX[n - 1 - i])
        solution ^= BITS[i]
    return ' '.join(answer)


LABEL = bytes.maketrans(b'0123456789 \n', bytes(range(16, 26)) + b'\x00\x80')
DECODE = bytes.maketrans(bytes(range(128, 193)) + b'@', bytes(range(65)) + b'|')


def unpack(data):
    size = len(data)
    raw = int.from_bytes(data.translate(LABEL), 'little')
    ones = int.from_bytes(b'\x01' * size, 'little')
    digits = raw & (ones * 15)
    mark = (raw >> 4) & ones
    end = mark & ~(mark >> 8)
    # Each decimal token has one or two digits. At its last byte take
    # the digit plus ten times its predecessor. The sum fits in a byte.
    pairs = digits * (1 + 10 * 256)
    packed = ((pairs | (ones << 7)) & (end * 255)) | ((raw >> 1) & (ones << 6))
    return packed.to_bytes(size, 'little').translate(DECODE, b'\x00').split(b'|')


def solve(data):
    lines = unpack(data)
    answers = []
    i = 1
    for _ in range(lines[0][0]):
        n, count = lines[i]
        answers.append(cover(lines[i+1:i+n+1], n, count))
        i += n + 1
    return '\n'.join(answers)


if __name__ == '__main__':
    src = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    dst = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name, = os.listdir(src)
    with open(src + '/' + name, 'rb', 0) as fin, open(dst + '/' + name[:-3] + '.out', 'wb') as fout:
        fout.write(solve(fin.read()).encode())
    os._exit(0)
