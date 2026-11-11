# Documentation

The maintained website is [skyloc documentation](https://ysbach.github.io/skyloc/).
It uses Quarto/QMD for guides and quartodoc for the API. Existing Sphinx
sources remain available as legacy material; they do not drive the Pages
workflow.

## Build locally

Install [Quarto 1.9.37](https://quarto.org/docs/get-started/) and run from
the repository root:

```sh
uv venv --python 3.13 .venv-docs
uv pip install --python .venv-docs/bin/python -r docs/requirements-quarto.txt .
make docs-build
```

The HTML is in `docs/quarto/_site/`. Use `make docs-preview` for a local
preview that re-renders edits. To use an already prepared environment,
pass its absolute Python path, for example
`make docs-build DOCS_PYTHON="$PWD/.venv/bin/python"`.

`make` puts this checkout's `src/` first on the Python path, so previewed
examples and generated API pages use the same code after a source edit.
It does not install or synchronize environments. Never run `uv sync`
or `uv pip sync` against the shared scientific environment.

## Edit the right source

Prioritize the seven tracked notebooks and the tracked CLI guide when
expanding the website. Notebook QMD guides embed the full original content
below their context and current API links; they do not rewrite the cells.
Untracked solar material is
supplemental, and unlisted dust/testing notebooks stay outside the build.

| Change | Edit |
|---|---|
| Landing page or quickstart | `docs/quarto/index.qmd` or `quickstart.qmd` |
| Solar-spectrum guide | `docs/_solar-spectrum-content.qmd` for shared content; `docs/solar_spectrum.qmd` and `docs/quarto/solar-spectrum.qmd` for page settings |
| Solar reference and provenance | `src/skyloc/data/README.md`, included by `docs/quarto/solar-reference.qmd` |
| Other guides | `docs/quarto/guides/` |
| API explanation or signature | Its source docstring or definition under `src/skyloc/` |
| API selection or navigation | `docs/quarto/_quarto.yml` |

The standalone solar pages are `docs/solar_spectrum.qmd` and
`docs/solar_reference.qmd`. Render them into the same output directory so
their reference links work; the website uses its own page wrappers.

The small offline tutorials execute on every build, including source-only
changes. A failing example stops the build. `make docs-build` first stages
the seven tracked notebooks in `docs/quarto/notebooks/`; their source bytes
are checked unchanged and `execute.ipynb: false` renders their saved outputs
without running cells. Guides use `{{< embed ... echo=true >}}` to display
the whole notebook on the guide page. External requests, local files, and
kernels are never part of the notebook build.

`docs/quarto/guides/notebooks/_metadata.yml` disables execution and extra
notebook-view links. It shifts body headings down one level to preserve a
single page title; use `#` for the QMD guide's own sections. Quarto's inline
embed omits stderr, so retain an optional complete-run link for notebooks
with saved stderr results or warnings.
Missing widget state or unsaved results cannot be restored by rendering.

The archive notice and `_metadata.yml` under `docs/quarto/notebooks/` are
maintained files. They add a visible historical-results notice and disable
execution without changing the notebook copies. Generated `.ipynb` files
in that directory stay ignored.

Keep guides task-focused: state required inputs, show a small result, and
link to the API for detail. Use at most five steps per procedure. Use marimo
for reactive explorations when controls improve an experiment; QMD remains
the website source.

Import convention: write `import skyloc as sloc` and qualify package calls
(`sloc.locator_twice(...)`). Use nested namespaces such as `sloc.geometry`
where an API lives there, and load a submodule explicitly only when needed.

## Publish automatically

1. Once, set **Settings → Pages → Build and deployment → Source** to
   **GitHub Actions** in `ysBach/skyloc`.
2. Review any `github-pages` environment protection rules. Rules requiring
   approval also require approval for each deployment.
3. Push documentation or source changes to `main`.
4. Check the **Docs** workflow; its deployment links to the published site.

Pull requests build and execute the same docs without deploying. A manual
workflow run on `main` can also deploy. Publication is independent of PyPI
releases, so the site describes `main`, which can be newer than PyPI.

The build installs this checkout and registry dependencies in a separate
environment, generates API pages, executes offline tutorials, and uploads
the site. A docs-only pass converts legacy RST display-math directives in
generated pages; library docstrings stay unchanged. Only the deployment
job receives Pages write and OIDC permissions.
Generated `api/`, `objects.json`, `.quarto/`, and `_site/` files are ignored;
commit source changes rather than generated output.

## Add a page and publish

After the one-time setup, a new QMD page does not need a navigation edit.
The project renders QMD files recursively, and **Guides → All pages** lists
authored pages automatically. The curated learning path stays separate so
established tutorials retain their reading order.

1. Create a page anywhere under `docs/quarto/`, for example
   `docs/quarto/guides/my-topic.qmd`. Give it a title and a short description:

   ```markdown
   ---
   title: My topic
   description: What the reader will learn.
   ---

   Start with the required inputs, then show a small example.
   ```

2. Add any images, included text, or data that the page uses. Reference them
   with relative paths. Keep new authored pages outside generated `api/`
   and `notebooks/` directories. Prefix reusable include files with `_` so
   Quarto does not treat them as standalone pages.

3. Commit the source files and push the commit to `main`:

   ```sh
   git add docs/quarto
   git commit -m "Add documentation for my topic"
   git push origin main
   ```

   Review your staged changes before committing. A local commit alone does
   not trigger GitHub Actions; a pull request builds without publishing.

4. Check the **Docs** workflow. After a successful deployment, the page is
   available at the README's documentation URL, in **Guides → All pages**,
   and in site search. Add a manual learning-path link only when useful.

### Files required for the initial setup

Committing only `docs/quarto/` is not enough for the first build. These
supporting sources must also be present in the same branch:

| Purpose | Required source |
| --- | --- |
| Build and deployment | `.github/workflows/docs.yml`, root `Makefile` |
| Documentation tools | `docs/requirements-quarto.txt`, `docs/normalize_api.py`, `docs/stage_notebooks.py` |
| Included content | `docs/_solar-spectrum-content.qmd`, the standalone `docs/solar_spectrum.qmd` and `docs/solar_reference.qmd` entry points, `src/skyloc/data/README.md`, and the seven original tracked notebooks |
| Package used by API and examples | Matching `src/skyloc/`, bundled data, `pyproject.toml`, and `MANIFEST.in` changes |
| Site instructions and ignore rules | `.gitignore`, `README.md`, `docs/README.md` |

GitHub builds a fresh checkout: local untracked files and uncommitted edits
are unavailable there. Commit any implementation imported by the package or
named in the API configuration, and the data used by executable tutorials.
Generated API pages, notebook copies, caches, and `_site/` remain ignored.

The recursive catalog uses [Quarto document listings](https://quarto.org/docs/websites/website-listings.html).

## Existing notebooks

`<code>_name.ipynb`

* `<code>`:
    * Numbers: general examples
    * BM: Benchmarks that shows why I chose certain implementation
