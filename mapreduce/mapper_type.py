
import sys
import csv

reader = csv.reader(sys.stdin)

for row in reader:
    if len(row) != 11:
        continue

    transaction_type = row[1]
    fraud = row[9]

    if fraud not in ("0", "1"):
        continue

    # Type, total transactions, fraud count
    print("{}\t1\t{}".format(transaction_type, fraud))
