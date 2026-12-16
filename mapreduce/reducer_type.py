
import sys

current_type = None
total = 0
fraud_count = 0

def output_result():
    if total > 0:
        rate = 100.0 * fraud_count / total
        print("{}\t{}\t{}\t{:.4f}".format(
            current_type, total, fraud_count, rate
        ))

for line in sys.stdin:
    parts = line.strip().split("\t")

    if len(parts) != 3:
        continue

    transaction_type = parts[0]
    count = int(parts[1])
    fraud = int(parts[2])

    if current_type != transaction_type:
        if current_type is not None:
            output_result()

        current_type = transaction_type
        total = 0
        fraud_count = 0

    total += count
    fraud_count += fraud

if current_type is not None:
    output_result()
