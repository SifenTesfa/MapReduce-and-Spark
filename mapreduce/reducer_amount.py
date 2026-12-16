
import sys

current_type = None
fraud_count = 0
total_cents = 0

def print_result():
    if current_type is not None:
        total_amount = total_cents / 100.0
        print("{}\t{}\t{:.2f}".format(
            current_type, fraud_count, total_amount
        ))

for line in sys.stdin:
    parts = line.strip().split("\t")

    if len(parts) != 3:
        continue

    transaction_type = parts[0]
    count = int(parts[1])
    amount_cents = int(parts[2])

    if current_type != transaction_type:
        print_result()
        current_type = transaction_type
        fraud_count = 0
        total_cents = 0

    fraud_count += count
    total_cents += amount_cents

print_result()
