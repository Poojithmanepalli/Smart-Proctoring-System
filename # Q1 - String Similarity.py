# Q1 - String Similarity

import sys

def z_algorithm(s: str):
    n = len(s)
    z = [0] * n
    l = r = 0
    for i in range(1, n):
        if i <= r:
            z[i] = min(r - i + 1, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] - 1 > r:
            l, r = i, i + z[i] - 1
    return z

def main():
    data = sys.stdin.read().strip().split()
    t = int(data[0])
    idx = 1
    out_lines = []
    for _ in range(t):
        s = data[idx]
        idx += 1
        z = z_algorithm(s)
        # similarity with itself is len(s), plus all z values
        total = len(s) + sum(z)
        out_lines.append(str(total))
    print("\n".join(out_lines))

if __name__ == "__main__":
    main()
