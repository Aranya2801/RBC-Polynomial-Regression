PY ?= python

.PHONY: all audit age retic test clean

all: audit age retic

audit:
	$(PY) -m experiments.audit_data

age:
	$(PY) -m experiments.age_curve

retic:
	$(PY) -m experiments.reticulocyte

test:
	$(PY) -m pytest -q

clean:
	rm -f figures/*.png results/*.json results/*.csv
