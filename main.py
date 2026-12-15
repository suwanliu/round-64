import os

# Row codes are indexed by bit length. Slot zero represents an empty set.
BITS = [0] + list(map((1).__lshift__, range(64)))
# A column occupies 66 bits: padding, 64 candidates, then an empty flag.
LANES = list(map((1).__lshift__, range(65, 1980, 66)))
ALL = sum(LANES)
STEP = (1 << 1980) - (ALL >> 65)
FULL = 2**64 - 1
INDEX = ('0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 '
         '16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 '
         '32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 '
         '48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63').split()


def prepare(i, rows, lines, columns, keep):
    line = iter(lines[i])
    j = next(line)
    mask = LANES[j]
    conflict = columns[j]
    for j in line:
        mask = mask | LANES[j]
        conflict = conflict | columns[j]
    rows[i] = mask
    keep[i] = FULL - conflict
    return mask


def search(left, available, ctx, budget=0):
    table, rows, lines, memo, columns, keep, unit, tries = ctx
    selected = 0
    while left:
        # Adding STEP subtracts 1 or 2 per column, depending on the borrow.
        # For an even lane 2*x both expose emptiness and clear the same bit
        # when intersected with 2*x.
        active = table & (available * unit)
        rest = active + STEP
        if rest & left:
            return -1

        work = active & rest
        while not (forced := (pending := work + STEP) & left):
            if budget <= 5 and (budget <= 0 or available.bit_count() < 2 * left.bit_count()):
                break
            i = available.bit_length()
            mask = rows[i] or prepare(i, rows, lines, columns, keep)
            tail = search(left ^ mask, available & keep[i], ctx, budget - 1)
            if tail >= 0:
                return selected + tail + BITS[i]
            available -= BITS[i]
            # Exhaustion ends speculation, leaving the exact search.
            budget -= next(tries, 64)
            # Removing a low bit from each column kept the highest choice.
            work ^= mask >> (65 - i)
        if forced:
            if not work:
                return selected | available
            while forced:
                # Flag j has bit length 66*(j+1), whose quotient by 67
                # is j for every column in the allowed range.
                bit = columns[forced.bit_length() // 67] & available
                if not bit:
                    return -1
                selected += bit
                i = bit.bit_length()
                left ^= rows[i] or prepare(i, rows, lines, columns, keep)
                available &= keep[i]
                forced &= left
            continue

        # Here every remaining column has candidates, so available determines left.
        if available in memo:
            return memo[available] | selected
        while not forced:
            work &= pending
            forced = (pending := work + STEP) & left
        choices = columns[forced.bit_length() // 67] & available
        best = -1
        while choices:
            i = choices.bit_length()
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


def cover(lines, n, count, answers):
    # Reversed rows put the earliest index at the highest bit.
    lines.insert(0, b'')
    columns = [0] * count
    for bit, row in zip(BITS, lines):
        for j in row:
            columns[j] = columns[j] + bit
    table = 0
    for m in columns[::-1]:
        table = (table << 66) | m
    left = ALL >> (1980 - 66 * count)
    ctx = table << 1, [0] * 65, lines, {}, columns, [0] * 65, left >> 64, iter(b'\x03' * 32)
    entries = table.bit_count()
    available = (1 << n) - 1
    if entries * 5 < 14 * n:
        budget = 22
        if entries < 2 * n + count % 2 or columns[0] in columns[1:]:
            # An inconsistent equation modulo two rules out a cover.
            pivots = {}
            for m in columns:
                equation = 2 * m + 1
                while equation:
                    equation ^= pivots.setdefault(equation.bit_length(), equation)
            if 1 in pivots:
                return '-1'
            # For equal sets the last row seen has the smallest input index.
            available = sum(dict(zip(map(frozenset, lines), BITS)).values())
    else:
        budget = 5 if answers.count('-1') * 3 > len(answers) else 10
    solution = search(left, available, ctx, budget)
    if solution < 0:
        return '-1'
    answer = []
    while solution:
        i = solution.bit_length()
        answer.append(INDEX[n - i])
        solution -= BITS[i]
    return ' '.join(answer)


DIGITS = b'\0\1\2\3\4\5\6\7\b\t'
LABEL = bytes.maketrans(b'0123456789 \n', DIGITS + b'\x10\x11')
DECODE = bytes.maketrans(b'\xa0\xa1\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9'
                         b'\xaa\xab\xac\xad\xae\xaf\xb0\xb1\xb2\xb3\1', DIGITS * 2 + b'|')


def solve(data):
    # At each separator keep the preceding byte (10 * previous + digit)
    # and the separator's low bit (1 for LF). Single digits have offsets
    # 160 and 170. The final LF leaves an empty line to stop the loop.
    data = b' ' + data
    size = len(data)
    raw = int.from_bytes(data.translate(LABEL), 'little')
    marks = raw & int.from_bytes(b'\x10' * size, 'little')
    packed = (raw * 2561) & (marks * 511 >> 12)
    lines = packed.to_bytes(size, 'little').translate(DECODE, b'\x00').split(b'|')
    answers = []
    i = 1
    while lines[i]:
        n, count = lines[i]
        answers.append(cover(lines[i+n:i:-1], n, count, answers))
        i += n + 1
    return '\n'.join(answers)


if __name__ == '__main__':
    src = os.getenv('MAKEFUN_INPUT_DIR', '/input')
    name, = os.listdir(src)
    dst = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
    with open(f'{src}/{name}', 'rb', 0) as fin, open(f'{dst}/{name[:-3]}.out', 'wb') as fout:
        fout.write(solve(fin.read()).encode())
    os._exit(0)
