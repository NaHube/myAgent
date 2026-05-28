# myAgent

## Install

Use the Python environment you plan to run with.
After dependency changes such as the CLI `rich` UI upgrade, rerun the install command for the environment you use.

Global Python:

```bash
py -3.12 -m pip install -e .
```

Project virtual environment:

```bash
.venv\Scripts\python.exe -m pip install -e .
```

## Run

Global Python:

```bash
cd D:\CodeNew\Agent_code
py -3.12 main.py
```

Project virtual environment:

```bash
.venv\Scripts\python.exe main.py
```

Console entry point:

```bash
myAgent
```

## Help

Show the CLI help:

```bash
python main.py --help
```

or:

```bash
myAgent --help
```

After startup:

- Type a message and press Enter.
- Use `/help` to list local commands.
- Use `/compact` to trigger manual context compression.
- Type `exit` or `quit` to stop.
