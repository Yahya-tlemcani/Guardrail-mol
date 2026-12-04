test:
	python -m ruff check .
	python -m pytest

fast:
	python scripts/run_experiment.py --fast
	python scripts/make_figures.py --fast

full:
	python scripts/download_data.py
	python scripts/run_experiment.py
	python scripts/make_figures.py
