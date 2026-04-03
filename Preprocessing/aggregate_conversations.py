import glob
import json
import os


def parse_md_file(path):
    """Return a list of (question, answer) pairs extracted from the markdown."""
    pairs = []
    question = None
    answer_lines = []

    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line.startswith("### "):
                # flush previous
                if question is not None:
                    answer = "\n".join(answer_lines).strip()
                    pairs.append((question, answer))
                question = line[4:].strip()
                answer_lines = []
            else:
                # accumulate answer lines only if we already have a question
                if question is not None:
                    answer_lines.append(line)

    # final flush
    if question is not None:
        answer = "\n".join(answer_lines).strip()
        pairs.append((question, answer))
    return pairs


def md_files_to_json(output_file="all_sheets.json"):
    """Convert all markdown files in the current directory into a JSON conversation list.

    Returns the number of entries written.
    """
    md_paths = glob.glob("*.md")
    all_conversations = []

    for md in md_paths:
        # skip this script if accidentally named .md
        if os.path.basename(md) == os.path.basename(__file__):
            continue
        pairs = parse_md_file(md)
        for q, a in pairs:
            convo = {"messages": [
                {"role": "user", "content": q},
                {"role": "assistant", "content": a}
            ]}
            all_conversations.append(convo)

    with open(output_file, "w", encoding="utf-8") as out:
        json.dump(all_conversations, out, indent=2, ensure_ascii=False)

    count = len(all_conversations)
    print(f"Written {count} conversations to {output_file}")
    return count


def merge_faq_json(existing_json, faq_json):
    """Append Q&A pairs from an FAQ-style JSON file to an existing conversation file.

    Returns the number of entries added.
    """
    with open(existing_json, encoding="utf-8") as f:
        conversations = json.load(f)

    with open(faq_json, encoding="utf-8") as f:
        faq = json.load(f)

    count_before = len(conversations)

    for category in faq.get("categories", []):
        for qa in category.get("questions", []):
            q = qa.get("question", "").strip()
            a = qa.get("answer", "").strip()
            if q and a:
                conversations.append({
                    "messages": [
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a}
                    ]
                })

    count_after = len(conversations)
    added = count_after - count_before

    with open(existing_json, "w", encoding="utf-8") as out:
        json.dump(conversations, out, indent=2, ensure_ascii=False)

    return added


if __name__ == "__main__":
    import sys

    output_file = "all_sheets.json"
    # first, convert all markdown files
    md_count = md_files_to_json(output_file)
    print(f"Added {md_count} entries from markdown files.")

    # then merge any FAQ JSONs specified on the command line
    total_added = 0
    for faq_path in sys.argv[1:]:
        if os.path.isfile(faq_path):
            added = merge_faq_json(output_file, faq_path)
            print(f"Added {added} entries from {faq_path}.")
            total_added += added
        else:
            print(f"Warning: {faq_path} not found, skipping.")

    if total_added > 0:
        print(f"Total additional entries added from JSON files: {total_added}")
    else:
        print("No JSON files merged.")

