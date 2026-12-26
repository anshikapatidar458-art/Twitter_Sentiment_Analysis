import csv
import random

topics = [
    "app", "website", "update", "product",
    "service", "interface", "software", "system",
    "feature", "platform", "tool", "program",
    "application", "dashboard", "design", "device",
    "browser", "portal", "extension", "game"
]

positive = [
    "The {t} is amazing.",
    "I love this {t}.",
    "The {t} works really well.",
    "I am happy with the {t}.",
    "The {t} is excellent.",
    "I had a wonderful experience with the {t}.",
    "The {t} is good and easy to use.",
    "I am impressed by the {t}.",
    "The {t} is awesome.",
    "I am satisfied with the {t}."
]

negative = [
    "The {t} is terrible.",
    "I hate this {t}.",
    "The {t} works very poorly.",
    "I am unhappy with the {t}.",
    "The {t} is bad.",
    "I had an awful experience with the {t}.",
    "The {t} is disappointing.",
    "I am frustrated by the {t}.",
    "The {t} is unreliable.",
    "I am dissatisfied with the {t}."
]

neutral = [
    "The {t} is available today.",
    "I tried the {t} yesterday.",
    "The {t} has a settings menu.",
    "The {t} was released this week.",
    "I have installed the {t}.",
    "The {t} has three sections.",
    "The {t} is on my device.",
    "I opened the {t} this morning.",
    "The {t} is listed on the website.",
    "The {t} is part of the package."
]

random.seed(42)
random.shuffle(topics)

rows = []
number = 1

for i, topic in enumerate(topics):

    if i < 14:
        split = "train"
    elif i < 17:
        split = "validation"
    else:
        split = "test"

    for label, sentences in [
        ("positive", positive),
        ("negative", negative),
        ("neutral", neutral)
    ]:
        for sentence in sentences:
            rows.append([
                f"T{number:03d}",
                f"topic_{topic}",
                sentence.format(t=topic),
                label,
                split
            ])
            number += 1

with open("data/Texts_v2.csv", "w",
          newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "text_id", "group_id", "text",
        "label", "split"
    ])

    writer.writerows(rows)

print("Dataset created successfully!")
print("Total records:", len(rows))