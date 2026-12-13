# Configuration file for the Sphinx documentation builder.

import sys
from pathlib import Path

# Document the checkout even when another version is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from clawdia import __version__

# -- Project information -----------------------------------------------------

project = "CLAWDIA"
author = "Miquel Lluís Llorens Monteagudo"
copyright = f"2024-2026, {author}"
version = release = __version__

# -- General configuration ---------------------------------------------------

extensions = [
    "numpydoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.githubpages",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

# Generate the individual API pages listed on the dictionaries overview.
autosummary_generate = ["clawdia.dictionaries.rst"]
# Use the implementation signature and document types in the docstrings.
autodoc_typehints = "none"

# Keep member summaries on the class page.
numpydoc_class_members_toctree = False
numpydoc_show_inherited_class_members = False

intersphinx_mapping = {
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}

add_module_names = False
toc_object_entries_show_parents = "hide"

# -- Options for HTML output -------------------------------------------------

templates_path = ["_templates"]
html_theme = "pydata_sphinx_theme"
html_baseurl = "https://miquellluis.github.io/CLAWDIA/"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = "_static/clawdia-logo.svg"

html_theme_options = {
    "logo": {"text": f"{project} v{version}"},
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/MiquelLluis/CLAWDIA",
            "icon": "fa-brands fa-square-github",
            "type": "fontawesome",
        }
    ],
    "secondary_sidebar_items": ["page-toc"],
    "show_nav_level": 0,
    "show_toc_level": 2,
    "navigation_depth": 3,
}
