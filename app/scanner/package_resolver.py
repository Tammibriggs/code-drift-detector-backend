import json
import re
import sys
from typing import Dict, Optional

def build_package_map(all_files: list[dict]) -> Dict[str, str]:
    """
    Builds a map of directory -> package name based on manifest files.
    All files contain a 'path' and 'content_bytes'.
    """
    package_map = {}
    
    for f in all_files:
        path = f["path"]
        content = f["content_bytes"]
        directory = path.rsplit("/", 1)[0] if "/" in path else ""
        
        # TS / JS (package.json)
        if path.endswith("package.json"):
            try:
                data = json.loads(content)
                if "name" in data:
                    package_map[directory] = data["name"]
            except Exception:
                pass
                
        # Go (go.mod)
        elif path.endswith("go.mod"):
            try:
                text = content.decode("utf-8")
                for line in text.splitlines():
                    if line.startswith("module "):
                        package_map[directory] = line.split()[1].strip()
                        break
            except Exception:
                pass
                
        # Python (pyproject.toml)
        elif path.endswith("pyproject.toml"):
            try:
                if sys.version_info >= (3, 11):
                    import tomllib
                    data = tomllib.loads(content.decode("utf-8"))
                    name = data.get("project", {}).get("name")
                    if name:
                        package_map[directory] = re.sub(r"[-.]", "_", name)
            except Exception:
                pass
                
        # Ruby (.gemspec)
        elif path.endswith(".gemspec"):
            try:
                text = content.decode("utf-8")
                match = re.search(r"\.name\s*=\s*(?:'|\")([^'\"]+)(?:'|\")", text)
                if match:
                    package_map[directory] = match.group(1)
            except Exception:
                pass

    # Python fallback (__init__.py)
    # Identify top-level Python packages (directories with __init__.py whose parent does not have __init__.py)
    python_pkg_dirs = {
        f["path"].rsplit("/", 1)[0] if "/" in f["path"] else ""
        for f in all_files if f["path"].endswith("__init__.py")
    }
    
    for d in python_pkg_dirs:
        parent_dir = d.rsplit("/", 1)[0] if "/" in d else ""
        # If the parent directory does not have an __init__.py, this is the root package!
        if parent_dir not in python_pkg_dirs:
            folder_name = d.split("/")[-1] if d else ""
            if folder_name and d not in package_map:
                package_map[d] = folder_name

    return package_map

def get_package_uri(file_path: str, package_map: Dict[str, str]) -> Optional[str]:
    """
    Finds the closest packageURI for a given file_path by walking up the directory tree.
    """
    directory = file_path.rsplit("/", 1)[0] if "/" in file_path else ""
    
    while directory:
        if directory in package_map:
            return package_map[directory]
        if "/" not in directory:
            if "" in package_map:
                return package_map[""]
            break
        directory = directory.rsplit("/", 1)[0]
        
    return package_map.get("")
