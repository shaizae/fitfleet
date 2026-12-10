# Tests and benchmarks

--8<-- "README.md:tests"

## This site

The guide pages take their text from `README.md`, between markers such as
`<!-- --8<-- [start:groups] -->` and `<!-- --8<-- [end:groups] -->`: edit the README, and the page follows.
The API reference is read from the docstrings.

```
pip install -e ".[docs]"
mkdocs serve             # preview at http://127.0.0.1:8000, reloads on every save
mkdocs build --strict    # what CI runs: a broken link or a missing README section fails it
```

CI builds the site on every push and publishes it to GitHub Pages from master.
