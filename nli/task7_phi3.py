import csv
import json
import time
import urllib.request

labels = {"entailment", "contradiction", "neutral"}

# Load sentence pairs
with open("data/analysis/snli_1.0_dev.tok") as file:
    sentences = file.read().splitlines()

# Load ground truth labels
with open("data/analysis/preds/6_snli_1.0_dev.csv") as file:
    rows = list(csv.DictReader(file))

assert len(sentences) == 2 * len(rows)

correct = 0
total = 0
invalid = 0
start = time.time()

# Test 10 valid examples
for i, row in enumerate(rows):

    if total >= 100:
        break

    actual = row["gt"]

    if actual not in labels:
        continue

    premise = sentences[2 * i]
    hypothesis = sentences[2 * i + 1]

    prompt = f"""Perform Natural Language Inference.

Entailment: The hypothesis must be true given the premise.
Contradiction: The hypothesis must be false given the premise.
Neutral: There is insufficient information to decide.

Premise: {premise}
Hypothesis: {hypothesis}

Respond with exactly one word: entailment, contradiction, or neutral.
Do not provide an explanation."""

    data = {
        "model": "phi3:mini",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0}
    }

    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)

    prediction = result["response"].strip().lower().rstrip(".")

    total += 1

    if prediction not in labels:
        invalid += 1

    if prediction == actual:
        correct += 1

    print(f"Example {total}")
    print(f"Actual: {actual}")
    print(f"Predicted: {prediction}")
    print(f"Correct: {prediction == actual}")
    print()

elapsed = time.time() - start
accuracy = correct / total * 100

print("Phi-3 Mini NLI Evaluation")
print(f"Total: {total}")
print(f"Correct: {correct}")
print(f"Invalid responses: {invalid}")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Time taken: {elapsed:.2f} seconds")
print(f"Estimated full run: {elapsed / total * 9842 / 3600:.2f} hours")
