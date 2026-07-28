
* `md_spec_extractor_v2.py` is the main script for extracting structured information from PDFs using OpenAI models. It implements a multi-step process to derive key scientific parameters such as atom count and simulation length, using various methods ordered by reliability.
* `schema_v2.json` defines the JSON Schema for the structured output of the extraction process, ensuring consistent formatting and organization of the extracted data.
* `prompts_v2.md` contains the prompts used for the OpenAI models to guide the extraction process, including instructions and examples for extracting specific information from the PDFs.
* `extract.ipynb` is a Jupyter notebook that uses the `md_spec_extractor_v2.py` script for extracting information from selected pdfs.
* `combine.ipynb` is a Jupyter notebook that combines the outputs from OpenAI models for comparison and analysis.
* `figures.Rmd` is an R Markdown file that generates figures and visualizations based on the extracted data.
