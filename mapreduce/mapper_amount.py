
import sys
import csv

reader = csv.reader(sys.stdin)

for row in reader:
    if len(row) != 11:
        continue

    # Only process fraudulent transactions
    if row[9] != "1":
        continue

    transaction_type = row[1]

    try:
        # Store amounts as integer cents to avoid
        # floating-point summation errors
        amount_cents = int(round(float(row[2]) * 100))
    except ValueError:
        continue

    print("{}\t1\t{}".format(
        transaction_type, amount_cents
    ))
