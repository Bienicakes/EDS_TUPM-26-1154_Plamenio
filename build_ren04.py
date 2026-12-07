import pathlib

root = pathlib.Path(".")
(root / "analysis").mkdir(parents=True, exist_ok=True)
(root / "static" / "css").mkdir(parents=True, exist_ok=True)
(root / "templates").mkdir(parents=True, exist_ok=True)
(root / "outputs" / "static").mkdir(parents=True, exist_ok=True)
(root / "outputs" / "animations").mkdir(parents=True, exist_ok=True)
(root / "outputs" / "tables").mkdir(parents=True, exist_ok=True)

(root / ".gitignore").write_text(".venv/\n__pycache__/\n*.pyc\n.env\ninstance/*.db\n.vscode/\n", encoding="utf-8")
(root / "analysis" / "__init__.py").write_text("", encoding="utf-8")
print("Directories and base files ready.")
