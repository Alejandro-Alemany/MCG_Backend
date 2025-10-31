from backend.app.drug_service import analyze_drugs

DEFAULT_DRUGS = ["Metformin", "Aspirin", "Escitalopram"]


def main() -> None:
    results = analyze_drugs(DEFAULT_DRUGS)
    with open("output.txt", "w", encoding="utf-8") as handle:
        for record in results:
            handle.write(f"{record['name']} - {record['url']}\n")
            for token in record["top_tokens"]:
                handle.write(f"{token}\n")
            if record.get("description"):
                handle.write(f"Summary: {record['description']}\n")
            handle.write("\n")
    print("Saved output.txt")


if __name__ == "__main__":
    main()
