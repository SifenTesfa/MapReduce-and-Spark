
import sys
import csv

reader = csv.reader(sys.stdin)

for row in reader:
    if len(row) != 11:
        continue

    # Only fraudulent transactions
    if row[9] != "1":
        continue

    hour = row[0]

    print("{}\t1".format(hour))
