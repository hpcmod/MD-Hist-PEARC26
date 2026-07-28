A.N. Simakov, N.A. Simakov. Moore’s Law for Molecular Dynamics Simulations: An Initial Study. Poster Paper. PEARC ’26, Minneapolis, MN, USA.

* Poster paper: <https://doi.org/10.1145/3785462.3815824>.
* Poster itself: <MD_PEARC26_Poster.pdf>

Scripts and other material coming soon... 
# MD Simulation Characteristics Extraction

The overall goal of this project is to extract structured information about molecular dynamics (MD) simulations from the scientific literature, specifically from original research articles that report all-atomic (AA) or united-atom (UA) MD simulations. The extracted information includes metadata about the paper, details about the simulation setup, system characteristics, simulation duration, and atom counts.

Project layout:

* 01_GettingArticleRefs - retrieve article metadata and references from web of knowledge and with EndNote.
* 03_ManualReviews - manually review and annotate selected articles
* 02_GettingPDFs - download PDFs of selected articles
* 04_AI_Extraction_OpenAI_Models - use OpenAI models for automated extraction
* data - store extracted data in structured formats
   * publication_references - metadata about articles and their references
   * expert_reviews - manual annotations and reviews of selected articles
   * article_pdfs - downloaded PDF files of selected articles
   * extracted_info - structured JSON outputs from AI extraction
      * test - test outputs for accuracy evaluation
      * selected - final outputs for eligible articles


# PDF-to-JSON extraction

A PDF-to-JSON extraction pipeline for molecular dynamics (MD) papers using the OpenAI Responses API with Structured Outputs.

The project is designed for literature mining of **original research** articles that contain **all-atomic (AA)** or **united-atom (UA)** molecular dynamics simulations. It extracts structured metadata about the paper, simulation setup, systems, simulation duration, and atom counts.

## Scope

This project is interested in:

- **Original Research** articles
- **All-Atomic** MD
- **United-Atom** MD, where aliphatic hydrogens are merged into heavy atoms

This project is **not** interested in:

- Review articles
- Books
- Coarse-grained (CG) simulations where multiple heavy atoms are merged into beads/sites
- QCMM-only studies
- Papers without relevant AA/UA MD

## Main goals

The main scientific targets are:

- number of simulated systems
- independent runs / repetitions
- simulation duration per system
- total simulation duration
- atom counts per system
- typical and maximum atom counts
- methods used to infer atom counts when they are not directly reported

## Extraction design

The extraction is done in two stages:

### 1. LLM extraction
The model reads a single paper PDF and returns structured JSON using a strict JSON Schema.

The model extracts:

- paper metadata
- screening / eligibility
- system-level metadata
- simulation-length clues
- atom-count clues
- evidence snippets
- atom inference debug fields

### 2. Deterministic post-processing
Python recomputes atom counts from the extracted clues using deterministic formulas and precedence rules.

This separates:
- clue detection by the model
- arithmetic and method selection in Python

This makes debugging easier and improves consistency.

## Atom-count methods

Atom count methods are ordered from most preferred to less preferred:

1. **Direct**  
   Use explicitly reported atom count.

2. **From Chemical Formula**  
   Derive total atoms from molecular composition.

3. **From Volume**  
   Use:
   `N_atoms = 101 * Volume_nm3`

4. **Gyration Radius - From Volume**  
   Use:
   `N_atoms = 101 * (2 * (Rg + 0.4) + 2 * 1.5)^3`

5. **Globular Model - From Volume**  
   Use:
   `N_atoms = 101 * (2 * (0.224 * residues^0.392 + 0.4) + 2 * 1.5)^3`

6. **From PDB-Bank - Globular Model - From Volume**  
   Use residue count associated with a PDB structure and apply the globular model.

7. **Inferenced from text**  
   Last-resort textual approximation.

## Simulation length methods

Simulation length methods are ordered as:

1. **Direct**
2. **From steps and timestep**
3. **From repetitions and per-run length**
4. **Summed over segments**
5. **Inferenced from text**

Main formula:

`length_ns = steps * timestep_fs * 1e-6`

## JSON output structure

The main JSON structure contains:

- `paper`
- `screening`
- `summary_metrics`
- `systems`
- `evidence`

The `systems[]` array is the source of truth for scientific extraction.

`summary_metrics` is a rollup derived from eligible systems plus paper-level metadata.

## Screening logic

Detailed extraction is performed only if:

- `article_type` includes `Original Research`
- `md_simulation_types` includes `All-Atomic` or `United-Atom`

Otherwise the pipeline returns screening metadata only.

## Debugging strategy

The schema includes `atom_inference_debug` for each eligible system.

This block captures intermediate clues such as:

- direct atom count
- box size / volume
- gyration radius
- residue count from text
- residue count inferred from figures
- PDB code candidates
- chemical formula components
- method attempts
- selected method inputs
- candidate atom estimates
- failure reason

This makes atom-count failures inspectable instead of silent.

# Interactive development

```bash
uv venv -p 3.11
uv pip install pandas jupyterlab
uv pip install openpyxl

# for xml references
uv pip install lxml

# for PDF retrieval
uv pip install requests tenacity playwright
```