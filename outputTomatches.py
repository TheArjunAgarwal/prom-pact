import csv

def parse_output_to_csv(input_file="output.txt", output_file="matches.csv"):
    # Read Haskell-style output
    with open(input_file, "r", encoding="utf-8") as f:
        data = f.read()
    
    # Convert to Python structure
    pairs = eval(data)  # safe here since it's your own generated file
    
    rows = []

    for p1, p2 in pairs:
        # Split "Name-email"
        name1, email1 = p1.rsplit("-", 1)
        name2, email2 = p2.rsplit("-", 1)

        name1 = name1.strip()
        email1 = email1.strip()
        name2 = name2.strip()
        email2 = email2.strip()

        # Add both directions
        rows.append([name1, email1, name2, email2])
        rows.append([name2, email2, name1, email1])

    # Write CSV
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "mail", "match", "matchmail"])  # header
        writer.writerows(rows)

    print(f"✅ CSV saved to {output_file}")


if __name__ == "__main__":
    parse_output_to_csv()