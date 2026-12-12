import csv

file_path = "data/analysis/preds/6_snli_1.0_dev.csv"

correct = 0
total = 0
skipped = 0

labels = {"entailment", "contradiction", "neutral"}

with open(file_path) as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["gt"] not in labels:
            skipped += 1
            continue

        total += 1

        if row["gt"] == row["pred"]:
            correct += 1

accuracy = (correct / total) * 100

results = (
    "Bowman/LSTM NLI Evaluation\n"
    f"Total examples evaluated: {total}\n"
    f"Correct predictions: {correct}\n"
    f"Incorrect predictions: {total - correct}\n"
    f"Skipped examples: {skipped}\n"
    f"Accuracy: {accuracy:.2f}%\n"
)

print(results)

with open("bowman_accuracy.txt", "w") as file:
    file.write(results)
