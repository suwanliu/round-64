"""Lexicographically first exact cover for each matrix in one batch."""
import os

INDEX = [str(i) for i in range(64)]
BITS = [1 << i for i in range(64)]
LANES = [1 << (65 * j) for j in range(30)]
UNITS = [sum(LANES[:n]) for n in range(31)]
GUARDS = UNITS[30] << 64
FULL = (1 << 64) - 1


def prepare(i, lines, columns, rows, keep):
    # Most searches touch only part of the matrix. Cache on first use.
    mask = conflict = 0
    for j in lines[i]:
        mask |= LANES[j]
        conflict |= columns[j]
    rows[i] = mask
    keep[i] = FULL ^ conflict
    return mask


def witness(left, available, ctx):
    table, unit, rows, lines, failed, columns, keep = ctx
    selected = 0
    while left:
        active = table & (available * unit)
        # Subtract one only in uncovered lanes. The lowest guard
        # that borrows identifies an empty lane, even across gaps.
        rest = active - left
        if rest & GUARDS:
            return -1
        work = active & rest
        rest = work - left
        bad = rest & GUARDS
        if bad:
            # Removing one bit emptied this column: force its row.
            bit = columns[(bad & -bad).bit_length() // 65 - 1] & available
            selected |= bit
            i = bit.bit_length() - 1
            left ^= rows[i] or prepare(i, lines, columns, rows, keep)
            available &= keep[i]
            continue

        # After the empty-column test, the union of the available rows
        # equals left, so available alone is a sufficient cache key.
        if available in failed:
            return -1
        while True:
            work &= rest
            rest = work - left
            bad = rest & GUARDS
            if bad:
                break
        choices = columns[(bad & -bad).bit_length() // 65 - 1] & available
        while choices:
            i = choices.bit_length() - 1
            mask = rows[i] or prepare(i, lines, columns, rows, keep)
            tail = witness(left ^ mask, available & keep[i], ctx)
            if tail >= 0:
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
    if 0 in columns:
        return '-1'
    table = 0
    for m in reversed(columns):
        table = (table << 65) | m
    rows = [0] * n
    keep = rows.copy()
    left = UNITS[count]
    ctx = table, left, rows, lines, set(), columns, keep
    available = (1 << n) - 1
    solution = 0
    answer = []
    while left:
        # Include the earliest row iff some completion contains it.
        # A previous witness can prove this without another search.
        i = available.bit_length() - 1
        bit = BITS[i]
        mask = rows[i] or prepare(i, lines, columns, rows, keep)
        if not solution & bit:
            tail = witness(left ^ mask, available & keep[i], ctx)
            if tail < 0:
                available ^= bit
                if not available:
                    return '-1'
                # After four failed starts, check the whole residual problem.
                if not solution and i == n - 4:
                    solution = witness(left, available, ctx)
                    if solution < 0:
                        return '-1'
                continue
            solution = tail
        answer.append(INDEX[n - 1 - i])
        left ^= mask
        available &= keep[i]
    return ' '.join(answer)


# Label digits with bit 4 and newlines with bit 7. Emit numbers with
# bit 7 set so digit zero survives deletion of empty byte positions.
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
    with open(src + '/' + name, 'rb') as source:
        result = solve(source.read())
    with open(dst + '/' + name[:-3] + '.out', 'wb') as target:
        target.write(result.encode())
    # The grader runs one batch per process. Both files are closed.
    os._exit(0)
