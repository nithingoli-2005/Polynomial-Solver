import json
from fractions import Fraction

def decode_value(entry):
    """Convert the 'value' from given base into decimal integer."""
    base = int(entry['base'])
    return int(entry['value'].lower(), base)

def parse_points_from_json(file_path):
    """Read JSON file and extract k and list of (x, y) points."""
    with open(file_path, 'r') as f:
        data = json.load(f)

    k = int(data['keys']['k'])
    points = []
    for key, val in data.items():
        if key == 'keys':
            continue
        x = int(key)
        y = decode_value(val)
        points.append((x, y))

    points.sort(key=lambda t: t[0])  # sort by x
    return k, points

def build_vandermonde(points, degree):
    """Build Vandermonde system for polynomial fitting."""
    A = []
    b = []
    for x, y in points:
        row = [Fraction(x) ** p for p in range(degree, -1, -1)]
        A.append(row)
        b.append(Fraction(y))
    return A, b

def solve_linear(A, b):
    """Solve Ax = b using Gaussian elimination with Fractions."""
    n = len(A)
    M = [row[:] + [bval] for row, bval in zip(A, b)]

    for col in range(n):
        pivot_row = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot_row = r
                break
        if pivot_row is None:
            raise ValueError("Singular matrix")
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]
        pivot = M[col][col]
        M[col] = [val / pivot for val in M[col]]
        for r in range(n):
            if r == col:
                continue
            factor = M[r][col]
            if factor != 0:
                M[r] = [M[r][c] - factor * M[col][c] for c in range(n + 1)]

    return [M[r][-1] for r in range(n)]

def find_constant_c(file_path):
    k, points = parse_points_from_json(file_path)
    degree = k - 1
    points = points[:k]  # take first k points
    A, b = build_vandermonde(points, degree)
    coeffs = solve_linear(A, b)
    return coeffs[-1]  # constant term

if __name__ == "__main__":
    file_path = "input.json"  # change to your JSON filename
    c = find_constant_c(file_path)
    print(c)
