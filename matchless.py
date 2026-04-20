import csv

def normalize(value):
    return value.strip().lower()  # strip spaces + normalize case

def get_first_column_values(file_path):
    values = set()
    with open(file_path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if row:  # skip empty rows
                cleaned = normalize(row[0])
                if cleaned:  # skip empty after stripping
                    values.add(cleaned)
    return values

file1 = "matches.csv"
file2 = "names.csv"

col1_values = get_first_column_values(file1)
col2_values = get_first_column_values(file2)

# Values in file2 but not in file1
difference = col2_values - col1_values

with open("matchless.txt", "w", encoding="utf-8") as out_file:
    out_file.write("Unmatched people\n")
    for val in sorted(difference):
        out_file.write(val + "\n")