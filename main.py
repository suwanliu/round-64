"""Lexicographically first exact cover for each matrix in one batch."""
import os

INDEX = [str(i) for i in range(64)]
BITS = [1 << i for i in range(64)]
LANES = [1 << (65 * j) for j in range(30)]
UNITS = [(1 << (65 * n)) // ((1 << 65) - 1) for n in range(31)]
FULL = (1 << 64) - 1


def prepare(i, rows, lines, columns, keep):
    # Each row has at least one column.
    line = iter(lines[i])
    j = next(line)
    mask = LANES[j]
    conflict = columns[j]
    for j in line:
        mask |= LANES[j]
        conflict |= columns[j]
    rows[i] = mask
    keep[i] = FULL - conflict
    return mask


def search(left, available, ctx, budget=0):
    table, rows, lines, memo, columns, keep, guard = ctx
    selected = 0
    while left:
        # The first empty column borrows through its guard bit.
        active = table & (available * left)
        rest = active - left
        if rest & guard:
            return -1

        # Clear the lowest candidate in every column. If all lanes
        # are now empty, every remaining row belongs to the cover.
        work = active & rest
        if not work:
            return selected | available
        while not (forced := ((guard - work) >> 64) & left):
            if budget <= 0 or (budget <= 5 and available.bit_count() < 2 * left.bit_count()):
                break
            i = available.bit_length() - 1
            mask = rows[i] or prepare(i, rows, lines, columns, keep)
            tail = search(left ^ mask, available & keep[i], ctx, budget - 1)
            if tail >= 0:
                return selected + tail + BITS[i]
            available -= BITS[i]
            budget -= 3
            # Each affected column had at least two candidates. Its
            # highest bit survived the low-bit removal, so erase it here.
            work ^= mask << i
        if forced:
            while forced:
                bit = columns[forced.bit_length() // 65] & available
                if not bit:
                    return -1
                selected += bit
                i = bit.bit_length() - 1
                left ^= rows[i] or prepare(i, rows, lines, columns, keep)
                available &= keep[i]
                forced &= left
            continue

        # Every uncovered column has candidates, so available determines left.
        if available in memo:
            return memo[available] | selected
        while not forced:
            work &= work - left
            forced = ((guard - work) >> 64) & left
        choices = columns[forced.bit_length() // 65] & available
        best = -1
        while choices:
            i = choices.bit_length() - 1
            mask = rows[i] or prepare(i, rows, lines, columns, keep)
            bit = BITS[i]
            remaining = available & keep[i]
            if (remaining | bit) > best:
                tail = search(left ^ mask, remaining, ctx) | bit
                if tail > best:
                    best = tail
            choices -= bit
        memo[available] = best
        return best | selected
    return selected


def cover(lines, n, count):
    # Rows arrive reversed. Earlier input rows have higher bits, so
    # the largest solution mask gives the first sorted row list.
    columns = [0] * count
    for bit, row in zip(BITS, lines):
        for j in row:
            columns[j] += bit
    table = 0
    for m in columns[::-1]:
        table = (table << 65) | m
    unit = UNITS[count]
    ctx = table, [0] * n, lines, {}, columns, [0] * n, unit << 64
    entries = table.bit_count()
    budget = 5 if entries < 2 * n else 17 if entries * 5 < n * 14 else 10
    solution = search(unit, (1 << n) - 1, ctx, budget)
    if solution < 0:
        return '-1'
    answer = []
    while solution:
        i = solution.bit_length() - 1
        answer.append(INDEX[n - 1 - i])
        solution -= BITS[i]
    return ' '.join(answer)


LABEL = bytes.maketrans(b'0123456789 \n', bytes(range(10)) + b'\x10\x18')
DECODE = bytes.maketrans(bytes(range(160, 170)) + bytes(range(240, 250)) + b'\x08',
                         bytes(range(10)) * 2 + b'|')


def unpack(data):
    # Each token ends just before a separator. At the last digit, take
    # ten times the previous byte plus this digit. A preceding space or
    # LF tags a single digit with 160 or 240. All sums fit in one byte.
    data = b' ' + data
    size = len(data)
    raw = int.from_bytes(data.translate(LABEL), 'little')
    marks = raw & int.from_bytes(b'\x10' * size, 'little')
    packed = ((raw * 2561) & (marks * 255 >> 12)) | ((marks >> 1) & raw)
    return packed.to_bytes(size, 'little').translate(DECODE, b'\x00').split(b'|')


def solve(data):
    lines = unpack(data)
    answers = []
    i = 1
    for _ in range(lines[0][0]):
        n, count = lines[i]
        answers.append(cover(lines[i+n:i:-1], n, count))
        i += n + 1
    return '\n'.join(answers)


if __name__ == '__main__':
    src = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    dst = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name, = os.listdir(src)
    with open(src + '/' + name, 'rb', 0) as fin, open(dst + '/' + name[:-3] + '.out', 'wb') as fout:
        fout.write(solve(fin.read()).encode())
    os._exit(0)
