
import sys
import csv

reader = csv.reader(sys.stdin)

for row in reader:
    if len(row) != 11:
        continue

    fraud = row[9]

    if fraud == "1":
        print("Fraud\t1")
    elif fraud == "0":
        print("Legitimate\t1")
