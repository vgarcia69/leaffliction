VENV		= .venv
PYTHON		= $(VENV)/bin/python3


all: help

$(VENV): requirements.txt
	python3.13 -m venv $(VENV)
	$(PYTHON) -m pip install -q -r requirements.txt
	touch $(VENV)

install: $(VENV)

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +


fclean: clean
	rm -rf $(VENV)

lint: $(VENV)
	$(PYTHON) -m flake8 --exclude=$(VENV),data .

re: fclean install

help:
	@echo "Targets:"
	@echo "  make install         create the virtual environment ($(VENV)) with python3.13"
	@echo "                       and install requirements.txt"
	@echo "  make lint            check code style with flake8 (ignores $(VENV) and data)"
	@echo "  make clean           remove Python caches"
	@echo "  make fclean          clean + remove the virtual environment"
	@echo "  make re              fclean + install"
	@echo "  make help            show this help (default target)"

.PHONY: all install lint clean fclean re help
