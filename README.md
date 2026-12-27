# Alumet Insight

[![Tests](https://img.shields.io/github/actions/workflow/status/thealanjason/alumet-insight/ci.yml?label=tests)](https://github.com/thealanjason/alumet-insight/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-how--to--use-blue)](docs/how-to-use.md)

Alumet Insight explores and visualizes output from [Alumet-agent](https://alumet-dev.github.io/user-book/start/install.html) measurements. Use the interactive dashboard or command-line tools to summarize experiments, export processed data, and inspect energy, power, utilization, and other metrics over time.

<img src="https://raw.githubusercontent.com/thealanjason/alumet-insight/main/images/layout.png" width="800" alt="Alumet Insight dashboard layout">

## Prerequisites

1. Input configuration and output files of [Alumet-agent](https://alumet-dev.github.io/user-book/start/install.html) measurement. Examples: [energy_measurement experiments](https://github.com/thealanjason/energy_measurement/tree/main/measurement_tools/alumet/experiments)

## Installation

### 1. From PyPI (recommended)

```bash
pip install alumet-insight
```

Python >= 3.10 is required.

### 2. From source install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/thealanjason/alumet-insight.git
cd alumet-insight
uv sync --extra dev
```

> [!NOTE]
> Contributors should keep the tree formatted and lint-clean. Install the Git hook once, then format and lint with:
>
> ```bash
> uv run pre-commit install
> uv run ruff format .
> uv run ruff check .
> ```
>
> CI checks the same rules on pull requests and does not rewrite commits.

## Usage

Alumet Insight supports two modes. The **Dashboard** is the primary interface for interactively exploring experiments in the browser. The **Command Line Interface** run summaries, CSV exports, and plot saves from the terminal.

> [!NOTE]
> After a PyPI install, run the commands below as written, for example `alumet-insight dashboard`.
> After a source install, run the same commands through uv, for example `uv run alumet-insight dashboard`.

### Dashboard

#### Get Started

```bash
alumet-insight dashboard
```

Open `http://localhost:8051` in your browser.

#### How to use the dashboard?

See the detailed dashboard guide [here](docs/how-to-use.md).

### Command Line Interface

1. Quick summary:

```bash
alumet-insight cli /path/to/alumet/experiment/dir --summary
```

2. Data processing and export as CSV:

```bash
alumet-insight cli /path/to/alumet/experiment/dir --export-csv /path/to/saved/results
```

with optional `--process-specific` flag to focus on process active region.

3. Visualize the processed data and save as figures:

```bash
alumet-insight cli /path/to/alumet/experiment/dir --export-figures /path/to/saved/results
```

with optional `--process-specific` flag to focus on process active region.

4. For a detailed overview of all the available features use

```bash
alumet-insight cli --help
```
