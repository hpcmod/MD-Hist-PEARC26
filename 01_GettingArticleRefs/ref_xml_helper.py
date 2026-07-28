from lxml import etree
import re
import random
from copy import deepcopy

# Conservative DOI regex
DOI_REGEX = re.compile(r"10\.\d{4,9}/[^\s<>\"']+")

def extract_year(record):
    nodes = record.xpath("./dates/year/style")
    if nodes and nodes[0].text and nodes[0].text.strip().isdigit():
        return int(nodes[0].text.strip())
    return 0  # push missing years to top

def extract_first_author(record):
    nodes = record.xpath("./contributors/authors/author/style")
    if nodes and nodes[0].text:
        return nodes[0].text.strip()
    return ""

def extract_pure_doi(record):
    """
    Extracts a DOI from <electronic-resource-num><style>...</style>
    Returns the DOI string or None.
    """
    nodes = record.xpath("./electronic-resource-num/style")
    if not nodes or not nodes[0].text:
        return None

    match = DOI_REGEX.search(nodes[0].text)
    return match.group(0) if match else None

def write_xml(base_tree, records, output_path):
    tree = deepcopy(base_tree)
    root = tree.getroot()
    records_parent = root.find("records")
    records_parent.clear()

    for r in records:
        records_parent.append(r)

    tree.write(
        output_path,
        encoding="utf-8",
        xml_declaration=True
    )
    
def read_xml(input_xml_filename):
    parser = etree.XMLParser(remove_blank_text=False)
    tree = etree.parse(input_xml_filename, parser)
    root = tree.getroot()
    return root

def randomize_articles(input_xml_filename, output_ordered, output_random, output_random_20, output_random_100, random_seed=42):
    root = read_xml(input_xml_filename)
    records_parent = root.find("records")

    original_records = records_parent.findall("record")

    seen_dois = set()
    kept_records = []

    removed_no_doi = 0
    removed_duplicate = 0

    # ---- FILTER (DOI + DEDUP) ----
    for record in original_records:
        doi = extract_pure_doi(record)

        if doi is None:
            removed_no_doi += 1
            continue

        if doi in seen_dois:
            removed_duplicate += 1
            continue

        seen_dois.add(doi)
        kept_records.append(record)

    # ---- SORT (YEAR, FIRST AUTHOR) ----
    ordered_records = sorted(
        kept_records,
        key=lambda r: (extract_year(r), extract_first_author(r))
    )

    # ---- WRITE ORDERED OUTPUT ----
    write_xml(tree, ordered_records, output_ordered)

    # ---- RANDOMIZE (DETERMINISTIC) ----
    rng = random.Random(random_seed)
    randomized_records = ordered_records.copy()
    rng.shuffle(randomized_records)

    write_xml(tree, randomized_records, output_random)

    # ---- RANDOM SUBSETS ----
    write_xml(
        tree,
        randomized_records[:20],
        output_random_20
    )

    write_xml(
        tree,
        randomized_records[:100],
        output_random_100
    )

    # ---- REPORT ----
    print(f"Removed (no DOI): {removed_no_doi}")
    print(f"Removed (duplicate DOI): {removed_duplicate}")
    print(f"Final record count: {len(ordered_records)}")
    print(f"Random seed used: {random_seed}")
    print("Outputs written:")
    print(f"  - {output_ordered}")
    print(f"  - {output_random}")
    print(f"  - {output_random_20}")
    print(f"  - {output_random_100}")
