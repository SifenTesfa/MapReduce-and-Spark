
import sys

current_hour = None
total = 0

for line in sys.stdin:
    hour, count = line.strip().split("\t")

    if hour != current_hour:
        if current_hour is not None:
            print("{}\t{}".format(current_hour, total))

        current_hour = hour
        total = 0

    total += int(count)

if current_hour is not None:
    print("{}\t{}".format(current_hour, total))
