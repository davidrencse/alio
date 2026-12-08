.PHONY: test verify install

test:
	python3 -B -m unittest discover -s tests -v

verify:
	python3 -B -m alio client-check --output evidence/terminal-client.json
	python3 -B tests/verify_opencode.py

install:
	python3 -B scripts/install.py
