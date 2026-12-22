VENV		= .venv
PYTHON		= $(VENV)/bin/python3

DATA		?= data/Apple
STAMP		= $(VENV)/.installed

all: help

$(STAMP): requirements.txt
	python3.13 -m venv --clear $(VENV)
	$(PYTHON) -m pip install -r requirements.txt
	touch $(STAMP)

install: $(STAMP)

distribution: $(STAMP)
	$(PYTHON) srcs/Distribution.py '$(DATA)'

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +


fclean: clean
	rm -rf $(VENV)

lint: $(STAMP)
	$(PYTHON) -m flake8 --exclude=$(STAMP),data .

re: fclean install

help:
	@echo "Targets:"
	@echo "  make install         create the virtual environment ($(VENV)) with python3.13"
	@echo "                       and install requirements.txt"
	@echo "  make distribution    show the image distribution of a plant directory"
	@echo "                       (DATA=<dir>, default: $(DATA))"
	@echo "  make lint            check code style with flake8 (ignores $(VENV) and data)"
	@echo "  make clean           remove Python caches"
	@echo "  make fclean          clean + remove the virtual environment"
	@echo "  make re              fclean + install"
	@echo "  make help            show this help (default target)"
	@echo ""
	@echo "Examples:"
	@echo "  make distribution DATA=data/Grape"
	@echo "  make distribution DATA=\"data/My Plant\"   (quotes needed for spaces)"

.PHONY: all install lint clean fclean re help distribution
