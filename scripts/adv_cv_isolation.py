"""Exclude shared Windows user packages from the adv_cv_project environment.

Installed inside this environment and loaded by its own .pth startup file.
VS Code's Python-environment picker does not always use the registered
kernelspec flags or Conda activation variables.
"""
import os
import site
import sys
from pathlib import Path


def disable_shared_user_packages():
    if os.name != 'nt' or Path(sys.prefix).name != 'adv_cv_project':
        return []

    def normalized(value):
        return os.path.normcase(os.path.abspath(os.fspath(value)))

    prefix = normalized(sys.prefix)
    user_sites = site.getusersitepackages()
    if isinstance(user_sites, str):
        user_sites = [user_sites]
    roots = [normalized(value) for value in [site.getuserbase(), *user_sites] if value]

    def shared(value):
        if not value:
            return False
        candidate = normalized(value)
        try:
            if os.path.commonpath([prefix, candidate]) == prefix:
                return False
            return any(os.path.commonpath([root, candidate]) == root for root in roots)
        except ValueError:  # Different Windows drive letters cannot overlap.
            return False

    removed = [value for value in sys.path if shared(value)]
    sys.path[:] = [value for value in sys.path if not shared(value)]
    site.ENABLE_USER_SITE = False
    os.environ['PYTHONNOUSERSITE'] = '1'
    return removed


removed_user_paths = disable_shared_user_packages()
