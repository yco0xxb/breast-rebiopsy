FROM python:3.13.9-slim-bookworm
WORKDIR study
COPY requirements.txt pyproject.toml ./
COPY code/lesionstudy code/lesionstudy
RUN python -m pip install --no-cache-dir .
COPY adaptation.yaml published_cells.json ./
ENTRYPOINT ["lesion-study"]
