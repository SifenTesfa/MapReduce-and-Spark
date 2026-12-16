
import sys

current_key = None
total = 0

for line in sys.stdin:
    key, value = line.strip().split("\t")

    if key != current_key:
        if current_key is not None:
            print(current_key, total, sep="\t")

        current_key = key
        total = 0

    total += int(value)

if current_key is not None:
    print(current_key, total, sep="\t")
